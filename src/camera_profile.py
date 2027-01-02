"""Camera profiles: per-model constants measured once, and a per-unit library.

The Celestron Origin writes its camera into every FITS header as
``CAMERA = 'Origin178-932f562381e97ce70'`` -- a model (``Origin178``) and a unit
ID. Several things this pipeline otherwise re-measures on every session, or takes
from a header that is wrong, are properties of that model or of that one unit:

* **Gain** (model, per ISO). The header's ``EGAIN`` is ~4.7x too high
  (0.0742 e-/ADU at ISO 200 against 0.0158 measured). ``measure_raw_gain`` is the
  photon-transfer two-point estimate on raw lights; the shipped table is its median
  over every session on disk (tools/measure_camera_profile.py), and a run checks it
  on two of its own lights before trusting it (``verify_gain``).
* **CFA equalisation prior** (model, per debayer method) -- see ``cfa_prior``.
* **Colour response** (model) -- see ``colour_slopes``.
* **Bad pixels and vignetting** (unit) -- ``CameraLibrary``, learned from the
  unit's own sessions under ``camera_library_dir()``.

Other makers: a DWARFLAB header names the instrument in ``INSTRUME`` ('DWARF mini')
and the lens in ``CAMERA`` ('TELE'/'WIDE'), and its camera setting is ``GAIN``, not
an ISO; the model is the two joined (``DWARFminiTele``) and ``GAIN`` takes the ISO's
place (``CameraId.setting``). A ZWO Seestar writes no ``CAMERA``: ``CREATOR = 'ZWO
Seestar S50'`` (``INSTRUME`` too on the S50, not the S50 Pro), the unit in ``TELESCOP``
('S50_cf12e54d'), the firmware in ``PROGRAM``, and ``GAIN`` is its setting (80 on the
S50). Its firmware 7.75 and later scale R and B before writing the raw FITS, so the
profile's gain is G's (``gain_channel``) and the others follow ``channel_scale``.

Everything here is a *prior*: a profile that does not match the data is reported
and ignored, never forced. A header without a recognised camera changes nothing.
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

_log = logging.getLogger("originstack")

_PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'camera_profiles')
_CAMERA_RE = re.compile(r'^\s*([A-Za-z][A-Za-z0-9_]*?)-([0-9a-fA-F]{8,})\s*$')


@dataclass(frozen=True)
class CameraId:
    model: str                    # 'Origin178'
    unit: Optional[str]           # '932f562381e97ce70', or None when only the model is known
    iso: Optional[int]            # the camera setting the profile is keyed by (see ``setting``)
    firmware: Optional[str]       # 'Origin 1.4.6084'
    setting: str = 'ISO'          # its name: 'ISO' (Origin) or 'gain' (DWARFLAB's GAIN setting)

    @property
    def label(self) -> str:
        """The name shown to people: the model, never the unit's serial number."""
        return self.model


# A serial number behind a model name: 'Origin178-932f562381e97ce70', 'S50 Pro_b884f566'
_SERIAL = re.compile(r'\b([A-Za-z][A-Za-z0-9_]*)-[0-9a-fA-F]{8,}\b'
                     r'|\b(S\d+(?:\s*Pro)?)_[0-9a-fA-F]{6,}\b')


def without_serial(name) -> str:
    """A camera or telescope name from a header as it is shown to people: the unit's serial
    number taken off ('Origin178', 'S50'), any other name unchanged. Only for display: what
    belongs to one unit (the learned vignette, telling two cameras apart) keeps the serial."""
    return _SERIAL.sub(lambda m: m.group(1) or m.group(2), str(name or ''))


# Cameras the Origin's core software (firmware 1.4.6084) knows how to drive, besides
# the built-in Origin178: its strings name these models. Only the Origin178 has a
# measured profile; the others are recognised so a run says what it is missing.
ORIGIN_PLATFORM_CAMERAS = ('Origin178', 'Origin678C', 'QHY183C', 'ASI183MC', 'ASI294MC')


def _int_setting(v) -> Optional[int]:
    try:
        return int(round(float(v))) if v is not None else None
    except (TypeError, ValueError):
        return None


# 'DWARF mini', 'DWARF3', 'DWARF II' -- not every telescope name that starts with
# "Dwarf" ('Dwarfstar 80')
_DWARF_NAME = re.compile(r'^DWARF(?:\s|\d|II\b|MINI\b|$)')


def _is_dwarflab(header) -> bool:
    """A DWARFLAB scope's header (``ORIGIN = 'DWARFLAB'``, or its instrument names)."""
    if header is None or not hasattr(header, 'get'):
        return False
    if str(header.get('ORIGIN') or '').strip().upper() == 'DWARFLAB':
        return True
    return any(_DWARF_NAME.match(str(header.get(k) or '').strip().upper())
               for k in ('INSTRUME', 'TELESCOP'))


# TELESCOP of a ZWO Seestar: model and unit, 'S50_cf12e54d', 'S50 Pro_b884f566'
_SEESTAR_TELESCOP = re.compile(r'^(S\d+(?:\s*Pro)?)_([0-9a-fA-F]{6,})$', re.IGNORECASE)


def _is_seestar(header) -> bool:
    """A ZWO Seestar's header (``CREATOR = 'ZWO Seestar S50'``; the S50 Pro writes no
    ``INSTRUME``, only ``CREATOR`` and ``TELESCOP``)."""
    if header is None or not hasattr(header, 'get'):
        return False
    return (str(header.get('CREATOR') or '').strip().upper().startswith('ZWO SEESTAR')
            or str(header.get('INSTRUME') or '').strip().upper().startswith('SEESTAR')
            or bool(_SEESTAR_TELESCOP.match(str(header.get('TELESCOP') or '').strip())))


def _seestar_id(header) -> CameraId:
    """'SeestarS50', 'SeestarS50Pro' (+ 'Wide' for the Pro's wide camera, another sensor);
    the unit from ``TELESCOP``, the firmware from ``PROGRAM``, ``GAIN`` as the setting."""
    tel = _SEESTAR_TELESCOP.match(str(header.get('TELESCOP') or '').strip())
    name = re.sub(r'^ZWO\s+', '', str(header.get('CREATOR') or '').strip(), flags=re.IGNORECASE)
    if not name.upper().startswith('SEESTAR'):
        name = str(header.get('INSTRUME') or '').strip()
    if not name.upper().startswith('SEESTAR'):
        name = 'Seestar ' + (tel.group(1) if tel else '')
    model = 'Seestar' + re.sub(r'[^A-Za-z0-9]', '', name[len('Seestar'):].title())
    if _int_setting(header.get('WIDECAM')) == 1:
        model += 'Wide'
    fw = str(header.get('PROGRAM') or '').strip()
    return CameraId(model=model, unit=tel.group(2).lower() if tel else None,
                    iso=_int_setting(header.get('GAIN')),
                    firmware=f"Seestar {fw}" if fw else None, setting='gain')


def setting_is_not_gain(header, camera: Optional[dict] = None) -> bool:
    """True when the header's ``GAIN`` is the camera's setting, not e-/ADU (DWARFLAB,
    ZWO Seestar: GAIN 80 is ~0.08 e-/ADU there)."""
    return ((camera or {}).get('setting') == 'gain' or _is_dwarflab(header)
            or _is_seestar(header))


def identify(header) -> Optional[CameraId]:
    """The camera behind a light frame's header, or None for an unknown one."""
    if header is None:
        return None
    try:
        cam = header.get('CAMERA')
    except Exception:
        return None
    if _is_seestar(header):
        return _seestar_id(header)
    if not cam:
        return None
    if _is_dwarflab(header):
        # CAMERA is only the lens ('TELE', 'WIDE'): the two of one scope are different
        # sensors, so the model is instrument + lens. GAIN is the scope's setting.
        inst = re.sub(r'[^A-Za-z0-9]', '', str(header.get('INSTRUME') or header.get('TELESCOP') or 'DWARF'))
        lens = re.sub(r'[^A-Za-z0-9]', '', str(cam)).title()
        fw = header.get('FIRMWARE')
        return CameraId(model=inst + lens, unit=None, iso=_int_setting(header.get('GAIN')),
                        firmware=f"DWARF {str(fw).strip()}" if fw else None, setting='gain')
    m = _CAMERA_RE.match(str(cam))
    model, unit = (m.group(1), m.group(2).lower()) if m else (str(cam).strip(), None)
    iso = _int_setting(header.get('ISOSPEED'))
    fw = header.get('CREATOR')
    return CameraId(model=model, unit=unit, iso=iso, firmware=str(fw).strip() if fw else None)


_PROFILE_CACHE: dict = {}


def load_profile(model: str) -> Optional[dict]:
    """The shipped profile of ``model`` (src/data/camera_profiles/<model>.json)."""
    if model in _PROFILE_CACHE:
        return _PROFILE_CACHE[model]
    prof = None
    path = os.path.join(_PROFILE_DIR, f"{model}.json")
    if re.fullmatch(r'[A-Za-z0-9_]+', model or '') and os.path.isfile(path):
        try:
            with open(path, encoding='utf-8') as f:
                prof = json.load(f)
        except (OSError, ValueError) as e:
            _log.warning("camera profile %s unreadable: %s", path, e)
    _PROFILE_CACHE[model] = prof
    return prof


def profile_for(cam: Optional[CameraId], shape=None) -> Optional[dict]:
    """The profile for ``cam`` when it exists and the frame geometry matches it
    (``shape``, or any of ``shapes`` for a camera whose read-out modes crop the
    sensor without changing its gain)."""
    if cam is None:
        return None
    prof = load_profile(cam.model)
    if prof is None:
        return None
    shapes = [tuple(v) for v in prof.get('shapes') or ([prof['shape']] if prof.get('shape') else [])]
    if shape is not None and shapes and tuple(shape[:2]) not in shapes:
        return None
    return prof


def _iso_entry(prof: dict, iso: Optional[int]) -> Optional[dict]:
    if prof is None or iso is None:
        return None
    return (prof.get('iso') or {}).get(str(int(iso)))


# ── Colour ───────────────────────────────────────────────────────────────────

def colour_slopes(camera: Optional[dict]):
    """(slope_BR, slope_GR) of instrumental colour against Gaia BP-RP for the camera
    ``resolve_camera`` found (``args._camera``), or None. Used by the solar colour
    fit only when a field has too few stars for a free fit."""
    if not camera:
        return None
    prof = load_profile(camera.get('model', ''))
    col = (prof or {}).get('colour') or {}
    # slopes measured through one filter (the Seestar's IR-cut; its 'LP' is dual-band)
    filters = [str(f).strip().upper() for f in col.get('filters') or []]
    if filters and str(camera.get('filter') or '').strip().upper() not in filters:
        return None
    try:
        return float(col['slope_br']), float(col['slope_gr'])
    except (KeyError, TypeError, ValueError):
        return None


# ── Gain ─────────────────────────────────────────────────────────────────────

def _clipped_var(d: np.ndarray, k: float = 4.0, iters: int = 4) -> float:
    """Variance after iterative k-sigma clipping. Not a MAD: Origin raw values come
    in coarse steps (tens of ADU), and a MAD of stepped data jumps between a few
    discrete values, which made a variance-vs-signal slope mostly quantisation."""
    d = d[np.isfinite(d)]
    if d.size < 100:
        return float('nan')
    m, s = float(np.median(d)), float(np.std(d))
    for _ in range(iters):
        sel = np.abs(d - m) < k * s
        if sel.sum() < 100:
            break
        m, s = float(d[sel].mean()), float(d[sel].std())
    # a k-sigma clip of a Gaussian keeps the core: undo its variance loss
    from math import erf, exp, pi, sqrt
    loss = erf(k / sqrt(2)) - 2 * k * exp(-k * k / 2) / sqrt(2 * pi)
    return s * s / loss


def raw_pair_gain(a: np.ndarray, b: np.ndarray, pattern: str, pedestal: float,
                  floor_var=None, border: int = 8,
                  min_signal: float = 1500.0) -> Optional[np.ndarray]:
    """Per-channel (R, G, B) gain in e-/ADU from two consecutive raw lights.

    Two-point photon transfer: in F1 - F2 everything static cancels (sky structure,
    vignetting, the sensor's fixed pattern), so var(F1 - F2) / 2 is the temporal
    noise, and gain = (signal - pedestal) / variance. Read and dark-current noise are
    left in the variance; on Origin skies (thousands of ADU above the pedestal) they
    are < 1% of it, and bins less than ``min_signal`` above the pedestal are not used.
    Sky-end signal bins only (the 5-60th percentile), where stars are rare."""
    from src.noise_model import _BIN_PCTS, _channel_sites
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    if a.shape != b.shape or a.ndim != 2:
        return None
    a = a[border:-border, border:-border]
    b = b[border:-border, border:-border]
    out = np.full(3, np.nan)
    for c in range(3):
        sites = _channel_sites(pattern, c)
        if not sites:
            return None
        ds, ss = [], []
        for dy, dx in sites:
            pa = a[dy::2, dx::2].astype(np.float64)
            pb = b[dy::2, dx::2].astype(np.float64)
            d = pa - pb
            ds.append((d - np.median(d[::3, ::3])).ravel())
            ss.append((0.5 * (pa + pb)).ravel())
        d, s = np.concatenate(ds), np.concatenate(ss)
        q = np.percentile(s[::7], _BIN_PCTS)
        g = []
        for lo, hi in zip(q[:-1], q[1:]):
            sel = (s >= lo) & (s < hi)
            if sel.sum() < 1000:
                continue
            sig = float(np.median(s[sel])) - pedestal
            var = _clipped_var(d[sel]) / 2.0
            if floor_var is not None:
                var -= float(floor_var[c])
            if sig > min_signal and var > 0:
                g.append(sig / var)
        if g:
            out[c] = float(np.median(g))
    return out if np.isfinite(out).any() else None


def measure_raw_gain(light_paths: Sequence[str], pattern: str, pedestal: float,
                     n_pairs: int = 6, floor_var=None,
                     min_signal: float = 1500.0) -> Optional[np.ndarray]:
    """Median per-channel gain over up to ``n_pairs`` consecutive light pairs spread
    through ``light_paths`` (time order). None when nothing could be measured."""
    from src.io_fits import load_frame
    n = len(light_paths)
    if n < 2:
        return None
    starts = sorted({int((j + 0.5) * (n - 1) / n_pairs) for j in range(min(n_pairs, n - 1))})
    gs = []
    for i in starts:
        try:
            a = load_frame(light_paths[i])[0]
            b = load_frame(light_paths[i + 1])[0]
        except Exception:
            continue
        g = raw_pair_gain(a, b, pattern, pedestal, floor_var=floor_var, min_signal=min_signal)
        if g is not None:
            gs.append(g)
    if not gs:
        return None
    return np.nanmedian(np.array(gs), axis=0)


def table_gain(prof: Optional[dict], iso: Optional[int]) -> Optional[float]:
    """The shipped e-/ADU of one raw ADU at ``iso`` (all channels share it)."""
    e = _iso_entry(prof, iso)
    try:
        g = float(e['gain_e_per_adu']) if e else None
    except (KeyError, TypeError, ValueError):
        return None
    return g if g and g > 0 else None


def table_floor(prof: Optional[dict], iso: Optional[int], firmware: Optional[str] = None):
    """Per-channel noise floor (ADU^2); times the square of the firmware's channel scale
    when the profile has one (``channel_scale``)."""
    e = _iso_entry(prof, iso)
    try:
        f = [float(v) for v in e['noise_floor_var_adu2']] if e else None
    except (KeyError, TypeError, ValueError):
        return None
    if not f or len(f) != 3:
        return None
    sc = channel_scale(prof, firmware)
    return f if sc is None else [v * s * s for v, s in zip(f, sc)]


def _version(text: Optional[str]):
    """'Seestar 7.75' -> (7, 75); None without a number."""
    m = re.search(r'(\d+(?:\.\d+)*)\s*$', str(text or ''))
    return tuple(int(p) for p in m.group(1).split('.')) if m else None


def channel_scale(prof: Optional[dict], firmware: Optional[str]) -> Optional[np.ndarray]:
    """The digital scale (R, G, B) the camera's firmware put on each channel before it
    wrote the raw FITS, or None when the profile does not know this firmware.

    ZWO Seestar S50 firmware 7.75 and later multiply R and B by ~1.6 (a white balance
    inside the "raw" subs); 4.43 and 4.70 do not. The profile lists the firmware ranges
    it measured (``channel_scale``: ``firmware_min`` / ``firmware_max``, inclusive); a
    version between them is unknown. A profile without the list has one scale (None)."""
    rules = (prof or {}).get('channel_scale')
    if not rules:
        return None
    v = _version(firmware)
    if v is None:
        return None
    for r in rules:
        lo, hi = _version(r.get('firmware_min')), _version(r.get('firmware_max'))
        if (lo is None or v >= lo) and (hi is None or v <= hi):
            try:
                sc = np.array([float(x) for x in r['rgb']], dtype=np.float64)
            except (KeyError, TypeError, ValueError):
                return None
            return sc if sc.shape == (3,) and np.all(sc > 0) else None
    return None


def gain_channel(prof: Optional[dict]) -> Optional[int]:
    """Index of the channel the profile's gain belongs to (``gain_channel``: 'G'), for a
    camera whose firmware scales the others; None when all channels share it."""
    ch = str((prof or {}).get('gain_channel') or '').strip().upper()
    return {'R': 0, 'G': 1, 'B': 2}.get(ch)


def table_gain_rgb(prof: Optional[dict], iso: Optional[int],
                   firmware: Optional[str] = None) -> Optional[list]:
    """Per-channel e- per raw ADU: the profile gain divided by the firmware's channel
    scale. None when the profile has no gain or no ``channel_scale`` for this firmware."""
    g = table_gain(prof, iso)
    sc = channel_scale(prof, firmware)
    if g is None or sc is None:
        return None
    return [float(g / s) for s in sc]


def table_pedestal(prof: Optional[dict], iso: Optional[int]) -> Optional[float]:
    e = _iso_entry(prof, iso)
    try:
        return float(e['pedestal_adu']) if e and 'pedestal_adu' in e else None
    except (TypeError, ValueError):
        return None


def table_min_signal(prof: Optional[dict]) -> float:
    """Least sky above the pedestal (ADU) a gain measurement uses for this camera:
    the profile's ``min_signal_adu``, else 1500 (the Origin's 16-bit-scaled ADU; a
    12-bit camera's whole night sky is below that)."""
    try:
        v = float((prof or {}).get('min_signal_adu', 1500.0))
    except (TypeError, ValueError):
        return 1500.0
    return v if v > 0 else 1500.0


GAIN_TOLERANCE = 0.15     # a session gain further than this from the table is not trusted


def verify_gain(prof: dict, iso: int, light_paths: Sequence[str], pattern: str,
                pedestal: Optional[float] = None, firmware: Optional[str] = None):
    """``(table_gain, measured, ok)``: the table value checked on one consecutive pair
    of this session's own lights (the middle two). ``ok`` is False when the table has
    no entry, or the measurement lands further than ``GAIN_TOLERANCE`` from it -- a
    firmware change or another camera mode would show up that way. ``measured`` is
    None when the pair could not be measured, and the table is then used unchecked.
    A profile with a ``gain_channel`` is checked on that channel alone (the firmware
    may scale the others: ``channel_scale``)."""
    g_tab = table_gain(prof, iso)
    if g_tab is None:
        return None, None, False
    ped = pedestal if pedestal is not None else table_pedestal(prof, iso)
    if ped is None or len(light_paths) < 2:
        return g_tab, None, True
    m = len(light_paths) // 2
    meas = measure_raw_gain(list(light_paths)[m - 1:m + 1], pattern, ped, n_pairs=1,
                            floor_var=table_floor(prof, iso, firmware),
                            min_signal=table_min_signal(prof))
    ch = gain_channel(prof)
    if meas is None or not np.isfinite(meas[ch] if ch is not None else meas).any():
        return g_tab, None, True
    g_meas = float(meas[ch]) if ch is not None else float(np.nanmedian(meas))
    return g_tab, g_meas, abs(g_meas / g_tab - 1.0) <= GAIN_TOLERANCE


def _unbinned(header) -> bool:
    try:
        return all(int(header.get(k) or 1) == 1 for k in ('XBINNING', 'YBINNING'))
    except (TypeError, ValueError, AttributeError):
        return False


def resolve_camera(lights, args, verify: bool = False) -> Optional[dict]:
    """Identify the camera of a target's lights and, with ``verify``, check the
    profile's gain on two of them. Stores the result on ``args._camera`` (``model``,
    ``unit``, ``iso``, ``gain`` -- None unless the profile has one that the session
    did not contradict -- and ``gain_measured``) and returns it; None for a camera
    without a profile. Prints one line."""
    from src.utils import safe_print
    args._camera = None
    if not lights:
        return None
    hdr = getattr(lights[0], 'header', None)
    cam = identify(hdr)
    try:
        shape = (int(hdr.get('NAXIS2')), int(hdr.get('NAXIS1')))
    except Exception:
        shape = None
    prof = profile_for(cam, shape)
    if prof is None:
        if cam is None:
            return None
        # recorded anyway, without a gain: downstream steps that are specific to a
        # profiled camera (the learned deconvolution, the colour-slope prior, the
        # profile gain) then know this is another camera and stay off
        info = {'model': cam.model, 'unit': cam.unit, 'iso': cam.iso, 'gain': None,
                'gain_measured': None, 'label': cam.label, 'profiled': False,
                'setting': cam.setting,
                # a profiled model at another, unbinned frame size: a crop of the sensor,
                # whose pedestal is the profile's (its gain is not taken)
                'crop_mode': load_profile(cam.model) is not None and _unbinned(hdr)}
        why = ("no measured profile yet" if load_profile(cam.model) is None
               else f"frame size {shape} differs from its profile")
        known = " (a camera the Origin platform supports)" if cam.model in ORIGIN_PLATFORM_CAMERAS else ""
        safe_print(f"  Camera: {cam.label}{known}, {cam.setting} {cam.iso} -- {why}; gain from this "
                   f"session's own noise, Origin178-trained steps not applied automatically")
        args._camera = info
        return info
    info = {'model': cam.model, 'unit': cam.unit, 'iso': cam.iso, 'gain': None,
            'gain_measured': None, 'label': cam.label, 'profiled': True,
            'setting': cam.setting, 'firmware': cam.firmware, 'gain_rgb': None,
            'filter': str(hdr.get('FILTER') or '').strip() or None}
    g_tab = table_gain(prof, cam.iso)
    msg = f"  Camera: {cam.label}, {cam.setting} {cam.iso}"
    # a read-out mode the gain was not measured in (DWARF mini astro mode; GAIN 0 comes
    # from planetary RAW frames): the gain counts only once this session agrees, unless
    # the setting's own entry was measured at this frame size (``measured_shapes``)
    measured_here = {tuple(v) for v in (_iso_entry(prof, cam.iso) or {}).get('measured_shapes') or []}
    unverified = shape is not None and tuple(shape[:2]) in {
        tuple(v) for v in prof.get('unverified_shapes') or []} - measured_here
    if g_tab is None:
        msg += f" -- no profiled gain at this {cam.setting}"
    elif unverified and not verify:
        msg += (f" -- profile gain {g_tab:.4g} e-/ADU not used: measured in another read-out "
                f"mode, checked on photometry runs only")
    elif not verify:
        info['gain'] = g_tab
        msg += f", gain {g_tab:.4f} e-/ADU (profile)"
    else:
        pattern = str(hdr.get('BAYERPAT') or prof.get('bayer') or 'RGGB').strip().upper()
        _, g_meas, ok = verify_gain(prof, cam.iso, [f.path for f in lights], pattern,
                                    firmware=cam.firmware)
        info['gain_measured'] = g_meas
        if ok and unverified and g_meas is None:
            msg += (f" -- profile gain {g_tab:.4g} e-/ADU not used: measured in another "
                    f"read-out mode, and this session's sky is too faint to check it")
        elif ok:
            info['gain'] = g_tab
            msg += f", gain {g_tab:.4f} e-/ADU (profile" + (
                f"; this session {g_meas:.4f})" if g_meas is not None else ", unchecked)")
        else:
            msg += (f" -- profile gain {g_tab:.4f} e-/ADU does not match this session's "
                    f"{g_meas:.4f}; not used")
    egain = None
    try:
        egain = float(hdr.get('EGAIN')) if hdr.get('EGAIN') is not None else None
    except (TypeError, ValueError):
        pass
    if info['gain'] and egain and abs(egain / info['gain'] - 1.0) > 0.5:
        msg += f"; header EGAIN {egain:.4f} ignored"
    if info['gain'] and gain_channel(prof) is not None:
        # the gain is one channel's; the others follow from the firmware's scale
        info['gain_rgb'] = table_gain_rgb(prof, cam.iso, cam.firmware)
        ch = 'RGB'[gain_channel(prof)]
        msg += (f" ({ch}; R {info['gain_rgb'][0]:.4f} B {info['gain_rgb'][2]:.4f} at {cam.firmware})"
                if info['gain_rgb'] else
                f" ({ch} only: R/B scale of {cam.firmware or 'this firmware'} not measured)")
    if prof.get('provisional'):
        # numbers taken from another project's measurements, not yet checked by ours
        info['provisional'] = True
        msg += "; provisional profile"
    safe_print(msg)
    args._camera = info
    return info
