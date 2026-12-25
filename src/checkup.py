"""``checkup``: what is most worth fixing in a picture, from measurements.

``python originstack.py checkup IMAGE`` reads a linear stack (FITS, TIFF, XISF from any program) or
a finished picture (JPEG, PNG) and writes ``<stem>_checkup.html`` (``src/checkup_report.py``) and
``<stem>_checkup.json``; given a folder of raw frames it stacks them first, with ``--checkup``.
``--checkup`` on a normal run adds what only a run knows: how the night went, and detail the
half-stacks disagree on.

``checkup_measure`` holds the numbers, this module the limits (``LIMITS``) and the words. Every
check ends as ``problem``, ``good`` or ``unknown`` (with the reason); a problem's ``level`` is
1 at its limit and grows by one per doubling, times the check's weight, and orders the report. There is no
overall score. ``guess`` marks a finding whose limit or cause is uncertain, and the report says so.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src import checkup_measure as cm
from src.i18n import T_, join, shown
from src.utils import safe_print

_log = logging.getLogger("originstack")

PICTURE_EXTS = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
TELESCOPES = ('origin', 'seestar', 'dwarf', 'other')
SEALED = {'origin': 'Celestron Origin', 'seestar': 'Seestar', 'dwarf': 'DWARF'}

# Where a measurement becomes a finding. Set from 132 real files (54 linear, 78 finished) on
# 2026-12-24; dev-notes/checkup.md has the ranges and what is still thin. ``side`` differs per
# telescope: the linear stacks of one Origin had a median of 0.46, most refractor stacks under 0.12.
LIMITS: Dict[str, float] = {
    'side': 0.25,            # width change from side to side / width in the middle
    'corner': 0.25,          # extra width at the corners / width in the middle
    'radial': 0.20,          # extra elongation at the edge, along or across the radius
    'stretch': 0.13,         # elongation shared by all stars: b/a = 0.88
    'gradient_linear': 5.0,  # sky slope / pixel noise
    'gradient_finished': 8.0,    # sky slope, 8-bit levels
    'gradient_colour': 8.0,      # slope of one colour against the others, 8-bit levels
    'grain': 7.0,            # sky noise, 8-bit levels
    'faint_snr': 1.0,        # faint parts of the object / pixel noise (a floor, not a ceiling)
    'black': 0.05,           # share of pixels at pure black
    'white': 0.004,          # share of pixels at pure white
    'white_area': 0.0002,    # largest burnt patch, share of the frame (io_fits' roll-off rule)
    'colour': 0.15,          # mag, star colours against Gaia
    'tint': 8.0,             # sky colour, 8-bit levels between channels
    'bloat': 5.0,            # bright star disc / ordinary star width
    'bloat_cover': 0.005,    # share of the frame under those discs
    'unreproduced': 0.25,    # claimed detail the half-stacks do not repeat, by area
    'lost': 0.15,            # frames left out
    'haze': 0.75,            # 10th percentile of transparency (a floor)
    'focus': 0.15,           # change of star width over the session
    'sky_change': 0.5,       # change of sky brightness over the session
    'smear': 1.0,            # px moved during one sub
}
FAMILY_LIMITS = {'origin': {'side': 0.65}}
_EDGE_MIN_SNR = 5.0          # a shape pattern must stand this far above its fit error


@dataclass
class Result:
    """One check. ``marks`` are pictures for the report: (kind, data) pairs."""
    key: str
    name: str
    status: str                              # 'problem' | 'good' | 'unknown'
    text: str                                # what was found, in plain words
    fix: str = ''
    level: float = 0.0
    guess: str = ''                          # why this is uncertain, or ''
    numbers: Dict[str, Any] = field(default_factory=dict)
    marks: List[Tuple[str, Any]] = field(default_factory=list)


@dataclass
class Picture:
    """What is checked: a ``linear`` stack, a ``finished`` picture, or both from one run (same
    field, (H, W, 3) float32 on 0..65535, row 0 at the top as shown)."""
    linear: Optional[np.ndarray] = None
    finished: Optional[np.ndarray] = None
    header: Any = None                       # of the linear stack, for its unflipped data
    flipped: bool = False                    # ``linear`` was turned upside down for display
    telescope: str = 'unknown'
    night: Optional[Dict[str, Any]] = None   # session_report.write_session_report's result
    detail: Optional[Dict[str, Any]] = None  # detail_check.assess's result
    exposure: Optional[float] = None         # s, one sub
    rejected: Optional[Dict[str, int]] = None    # frames left out, by stage ('kept' too)
    offline: bool = False

    @property
    def main(self) -> np.ndarray:
        return self.finished if self.finished is not None else self.linear


def telescope_family(header) -> str:
    """'origin', 'seestar', 'dwarf', 'other' (a header that names something else) or 'unknown'."""
    if header is None:
        return 'unknown'
    from src.camera_profile import _is_dwarflab, _is_seestar, identify
    try:
        if _is_seestar(header):
            return 'seestar'
        if _is_dwarflab(header):
            return 'dwarf'
        cam = identify(header)
        names = ' '.join(str(header.get(k) or '') for k in ('TELESCOP', 'INSTRUME', 'CREATOR')).lower()
        if (cam is not None and cam.model.lower().startswith('origin')) or 'rasa6' in names \
                or 'celestron origin' in names:
            return 'origin'
        return 'other' if str(header.get('TELESCOP') or '').strip() else 'unknown'
    except Exception as exc:
        _log.debug("telescope not recognised: %s", exc)
        return 'unknown'


def limit(key: str, family: str = 'unknown') -> float:
    return FAMILY_LIMITS.get(family, {}).get(key, LIMITS[key])


def level_of(ratio: float, weight: float = 1.0) -> float:
    """1 at the limit, +1 per doubling, at most 4, times ``weight``; under 1 below the limit."""
    if not ratio > 0:
        return 0.0
    return weight * (min(1 + math.log2(ratio), 4.0) if ratio >= 1 else ratio)


_TOWARD = {'top left': T_('toward the top left'), 'top': T_('toward the top'), 'top right': T_('toward the top right'),
           'left': T_('toward the left'), 'right': T_('toward the right'),
           'bottom left': T_('toward the bottom left'), 'bottom': T_('toward the bottom'),
           'bottom right': T_('toward the bottom right')}


def where(dx: float, dy: float) -> str:
    """'toward the top left'... for a direction in the picture (y down)."""
    n = math.hypot(dx, dy) or 1.0
    v = 'bottom' if dy / n > 0.38 else 'top' if dy / n < -0.38 else ''
    h = 'right' if dx / n > 0.38 else 'left' if dx / n < -0.38 else ''
    return _TOWARD[f'{v} {h}'.strip() or 'right']


def _along(angle: float) -> str:
    """The line at ``angle`` degrees (up from the right) in words."""
    a = angle % 180
    if a < 22.5 or a >= 157.5:
        return T_('from side to side')
    if a < 67.5:
        return T_('from bottom left to top right')
    if a < 112.5:
        return T_('up and down')
    return T_('from top left to bottom right')


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def _no_stars(key: str, name: str) -> Result:
    return Result(key, name, 'unknown', T_('Fewer than {n} clean stars could be measured.', n=str(cm.MIN_STARS)))


def check_edges(q: Optional[Dict[str, Any]], pic: Picture) -> Result:
    """Star width and shape across the field."""
    name = T_('Stars across the field')
    if q is None:
        return _no_stars('edges', name)
    fam, sealed = pic.telescope, pic.telescope in SEALED
    nums = {'width_px': q['fwhm'], 'stars': q['n'], 'side_change': q['side'],
            'corner_growth': q['corner'], 'edge_elongation': q['radial'],
            'width_3x3_px': q['fwhm_grid'], 'roundness_3x3': q['ratio_grid']}

    def ratio(key):
        ok = q[key + '_snr'] >= _EDGE_MIN_SNR
        v = max(q[key], 0.0) if key != 'radial' else abs(q[key])
        return v / limit(key, fam) if ok else 0.0
    r_side, r_corner, r_radial = ratio('side'), ratio('corner'), ratio('radial')
    # stars at the edge can be drawn out only as far as they are seen to be: the fit's edge value
    # with nothing visible there is a shared stretch (check_round), not an edge fault
    if abs(q['e_radial_edge']) < 0.5 * limit('radial', fam):
        r_radial = 0.0
    top = max(r_side, r_corner, r_radial)
    if top < 1:
        text = T_('Stars are about equally sharp from edge to edge.')
        if q['side'] >= LIMITS['side'] and q['side_snr'] >= _EDGE_MIN_SNR:       # only the family's limit is wider
            text = T_('Stars are {percent}% wider {toward}, which is usual for a {telescope}.',
                      percent=f"{100 * q['side']:.0f}", toward=where(q['side_dx'], q['side_dy']),
                      telescope=SEALED[fam])
        return Result('edges', name, 'good', text, level=level_of(top), numbers=nums)
    unknown = T_('The telescope is not known, so the limit is a general one.') if fam == 'unknown' else ''
    if r_side == top:
        text = T_('Stars get wider {toward}: {percent}% wider there than on the opposite side, measured '
                  'against the middle.', toward=where(q['side_dx'], q['side_dy']), percent=f"{100 * q['side']:.0f}")
        fix = (T_('Nothing on this telescope can be adjusted: its optics are sealed. Crop the soft side a '
                  'little, or keep the target away from it.') if sealed else
               T_('Check for tilt: the camera may not sit square to the telescope. Look for a loose or '
                  'crooked adapter first.'))
    elif q['radial'] < 0 and r_radial == top:
        text = T_('Stars near the edges are drawn out around the middle of the picture, like a whirl.')
        fix = (T_('Shorten the exposures: this is what field rotation does within each frame on a '
                  'telescope without an equatorial mount.') if sealed else
               T_('If the mount is not equatorial, or is badly polar-aligned, that is field rotation: '
                  'shorten the exposures or improve the alignment. Otherwise check the distance from '
                  'the flattener to the camera.'))
        unknown = unknown or T_('Optics and field rotation can both look like this.')
    else:
        out = q['radial'] > 0 and r_radial >= 1
        wider = f"{100 * q['corner']:.0f}"
        text = (T_('Stars in the corners are stretched toward the middle of the picture.') if r_corner < 1 else
                T_('Stars in the corners are {percent}% wider than in the middle, and point toward the middle '
                   'of the picture.', percent=wider) if out else
                T_('Stars in the corners are {percent}% wider than in the middle.', percent=wider))
        fix = (T_('Nothing on this telescope can be adjusted: its optics are sealed. Crop the soft corners a '
                  'little, or keep the target away from them.') if sealed else
               T_('Check the distance from the flattener or coma corrector to the camera. With a '
                  'camera lens, close it down a stop. Or crop the corners.'))
    return Result('edges', name, 'problem', text, fix, level_of(top), unknown, nums,
                  [('corners', None)])


def check_round(q: Optional[Dict[str, Any]], pic: Picture) -> Result:
    """Elongation shared by all stars."""
    name = T_('Round stars')
    if q is None:
        return _no_stars('round', name)
    nums = {'elongation': q['stretch'], 'short_to_long_axis': q['ratio'], 'angle_deg': q['angle']}
    r = q['stretch'] / limit('stretch', pic.telescope) if q['stretch_snr'] >= _EDGE_MIN_SNR else 0.0
    if r < 1:
        return Result('round', name, 'good', T_('Stars are round.'), level=level_of(r), numbers=nums)
    text = T_('Stars everywhere are stretched the same way, {direction}: {percent}% longer than wide.',
              direction=_along(q['angle']), percent=f"{100 * (1 / q['ratio'] - 1):.0f}")
    fix = (T_('Shield the telescope from wind, check that the tripod stands firm and level, and try '
              'shorter exposures.') if pic.telescope in SEALED else
           T_('That is tracking or wind. Check polar alignment and guiding, or try shorter exposures.'))
    return Result('round', name, 'problem', text, fix, level_of(r), numbers=nums,
                  marks=[('stars', None)])


def check_gradient(g: Dict[str, Any], noise: float, pic: Picture) -> Result:
    name = T_('Even background')
    finished = pic.finished is not None
    unit = cm.LEVEL if finished else max(noise, 1e-9)
    pv, col = g['pv'] / unit, g['colour_pv'] / unit
    nums = {'slope': pv, 'unit': '8-bit levels' if finished else 'pixel noise',
            'colour_slope': col, 'colour_channel': g['colour_channel'],
            'smooth_share': g['explained'], 'object_share': g['object_frac']}
    lim = limit('gradient_finished' if finished else 'gradient_linear', pic.telescope)
    r = max(pv / lim, col / limit('gradient_colour') if finished else 0.0)
    if r < 1:
        return Result('gradient', name, 'good', T_('The background is even from edge to edge.'),
                      level=level_of(r), numbers=nums)
    if g['explained'] < 0.35:
        return Result('gradient', name, 'unknown', T_(
            'The background is uneven, but not as one smooth slope: nebulosity or mosaic seams look like '
            'this too.'), numbers=nums)
    guess = ('' if g['explained'] > 0.7 and g['object_frac'] < 0.45 else
             T_('Faint nebulosity across the field can look the same.'))
    side = where(g['dx'], g['dy'])
    if pv >= lim and finished:
        text = T_('The background brightens {toward}: about {levels} of 255 brightness levels from edge to edge.',
                  toward=side, levels=f'{pv:.0f}')
    elif pv >= lim:
        text = T_('The background brightens {toward}, by {times} times the noise of one pixel.',
                  toward=side, times=f'{pv:.0f}')
    else:
        text = {'R': T_('The background changes colour across the picture: red differs most.'),
                'G': T_('The background changes colour across the picture: green differs most.'),
                'B': T_('The background changes colour across the picture: blue differs most.')}[g['colour_channel']]
    if finished:
        fix = T_('Run background extraction before stretching. Shooting away from town glow and the Moon '
                 'helps too.')
        return Result('gradient', name, 'problem', text, fix, level_of(r), guess, nums,
                      [('gradient', (g['dx'], g['dy']))])
    return Result('gradient', name, 'problem', join(text, T_('That is normal for a stack before processing.')),
                  T_('Run background extraction before you stretch it.'), level_of(r, 0.6), guess, nums,
                  [('gradient', (g['dx'], g['dy']))])


def faint_snr(bl: Dict[str, Any], noise: float) -> Optional[float]:
    """Brightness of the object's faint parts (lower quarter of its blocks) over the pixel noise,
    or None when nothing extended stands out."""
    keep = bl['keep'].ravel()
    z = bl['lum'].ravel()
    r = z - bl['A'] @ np.linalg.lstsq(bl['A'][keep], z[keep], rcond=None)[0]
    s = max(1.4826 * float(np.median(np.abs(r[keep] - np.median(r[keep])))), 1e-9)
    obj = r[r > 5 * s]
    if obj.size < 0.03 * r.size or noise <= 0:
        return None
    return float(np.percentile(obj, 25) / noise)


def _sky_is_black(sky: Dict[str, Any]) -> bool:
    """The darkest sky of a finished picture sits at zero: its grain and colour are cut off."""
    return min(sky['rgb']) < 2 * cm.LEVEL


def check_noise(sky: Dict[str, Any], bl: Dict[str, Any], pic: Picture) -> Result:
    name = T_('Noise')
    more = T_('Gather more frames on this target: four times as many halve the noise.')
    if pic.finished is not None and pic.linear is None:
        if _sky_is_black(sky):
            return Result('noise', name, 'unknown', T_('The sky is too close to pure black to judge its noise.'))
        n = sky['noise'] / cm.LEVEL
        r = n / limit('grain')
        nums = {'sky_noise_levels': n}
        if r < 1:
            return Result('noise', name, 'good', T_('The sky is smooth enough: its grain does not stand out.'),
                          level=level_of(r), numbers=nums)
        return Result('noise', name, 'problem', T_(
            'The sky is grainy: neighbouring pixels differ by about {levels} of 255 brightness levels.',
            levels=f'{n:.0f}'), join(more, T_('Or stretch the faint parts less.')),
                      level_of(r), numbers=nums, marks=[('sky', None)])
    f = faint_snr(bl, sky['noise'])
    nums = {'sky_noise_adu': sky['noise'], 'faint_signal_to_noise': f}
    if f is None:
        return Result('noise', name, 'unknown', T_('No galaxy or nebula large enough to compare with the noise.'),
                      numbers=nums)
    r = limit('faint_snr') / max(f, 1e-6)
    if r < 1:
        return Result('noise', name, 'good', T_("The target's faint parts stand clear of the noise."),
                      level=level_of(r), numbers=nums)
    return Result('noise', name, 'problem', T_(
        "The target's faint parts are only {times} times as bright as the noise of one pixel, so stretching "
        'them will show grain.', times=f'{f:.1f}'), more, level_of(r),
                  numbers=nums, marks=[('sky', None)])


def check_clipping(c: Dict[str, Any]) -> List[Result]:
    """Finished pictures: burnt highlights and crushed blacks, one result each."""
    r = max(c['white_area'] / limit('white_area'), c['white'] / limit('white'))
    nums = {'white_share': c['white'], 'largest_white_patch_share': c['white_area']}
    if r < 1:
        hi = Result('white', T_('Highlights'), 'good', T_(
            'Bright parts keep their detail: hardly anything is burnt to pure white.'), level=level_of(r), numbers=nums)
    else:
        patch = c['white_area'] / limit('white_area') >= 1
        hi = Result('white', T_('Highlights'), 'problem',
                    T_('The brightest part is burnt to pure white over {pixels} pixels, so its detail is gone.',
                       pixels=f"{c.get('white_px', 0):,}") if patch else
                    T_('{percent}% of the picture is pure white: the star cores have lost their colour.',
                       percent=f"{100 * c['white']:.1f}"),
                    T_('Stretch less, or protect the bright parts with a mask while you stretch.'),
                    level_of(r), numbers=nums, marks=[('white', c['white_at'])])
    r = c['black'] / limit('black')
    nums = {'black_share': c['black'], 'any_channel_black_share': c['black_any']}
    if r < 1:
        lo = Result('black', T_('Shadows'), 'good', T_('The sky is dark without being cut off to pure black.'),
                    level=level_of(r), numbers=nums)
    else:
        lo = Result('black', T_('Shadows'), 'problem', T_(
            '{percent}% of the picture is pure black. Faint detail there is lost, and the sky looks cut out.',
            percent=f"{100 * c['black']:.0f}"), T_('Set the black point lower, so the sky ends up dark grey.'),
                    level_of(r, 0.8), numbers=nums, marks=[('black', None)])
    return [hi, lo]


def check_sky_tint(sky: Dict[str, Any]) -> Result:
    """Finished pictures: the colour of the darkest sky."""
    name = T_('Background colour')
    if _sky_is_black(sky):
        return Result('tint', name, 'unknown', T_('The sky is too close to pure black to judge its colour.'))
    v = np.array(sky['rgb']) / cm.LEVEL
    d, r = float(np.ptp(v)), float(np.ptp(v)) / limit('tint')
    nums = {'sky_rgb_levels': [round(float(x), 1) for x in v]}
    if r < 1:
        return Result('tint', name, 'good', T_('The background is a neutral grey.'), level=level_of(r), numbers=nums)
    m = v - v.mean()
    k = int(np.argmax(np.abs(m)))
    word = ((T_('tinted red'), T_('tinted green'), T_('tinted blue')) if m[k] > 0 else
            (T_('tinted cyan'), T_('tinted magenta'), T_('tinted yellow')))[k]
    return Result('tint', name, 'problem',
                  T_('The darkest sky is {tinted}: its colours are {levels} of 255 levels apart.',
                     tinted=word, levels=f'{d:.0f}'),
                  T_('Neutralise the background, using a patch of empty sky as the reference.'),
                  level_of(r), T_('If nebulosity fills the picture, the tint may be real.'), nums,
                  [('tint', [float(x) for x in v])])


def check_star_colour(pic: Picture) -> Result:
    """Linear stacks: star colours against Gaia, solving the field first when it has no WCS."""
    name = T_('Star colours')
    if pic.linear is None:
        return Result('colour', name, 'unknown', T_(
            'Stretching bends the brightness scale, so star colours in a finished picture cannot be compared '
            'with the Gaia catalogue. Check the linear stack instead.'))
    from src.utils import is_mono_rgb
    if is_mono_rgb(pic.linear):
        return Result('colour', name, 'unknown', T_('The stack is black and white.'))
    img = pic.linear[::-1] if pic.flipped else pic.linear        # the header describes the file's rows
    try:
        from src.wcs import WCS
        header = pic.header
        solved = header is not None and WCS(header, naxis=2).has_celestial
        if not solved and header is not None:
            from src.debayer import luminance
            from src.local_solve import solve_header
            solved = solve_header(luminance(img), header, fetch=not pic.offline)
        if not solved:
            return Result('colour', name, 'unknown', T_(
                'The file does not say where in the sky it points, so its stars could not be matched to the '
                'Gaia catalogue.'))
        from src.color_calibrate import fit_channel_scales_solar
        fit = fit_channel_scales_solar(np.ascontiguousarray(img), header)
    except Exception as exc:
        _log.debug("checkup: star colours not measured", exc_info=True)
        return Result('colour', name, 'unknown', T_('The comparison with Gaia did not work ({error}).', error=str(exc)))
    if fit is None:
        return Result('colour', name, 'unknown',
                      T_('Too few stars could be matched to the Gaia catalogue (offline).') if pic.offline else
                      T_('Too few stars could be matched to the Gaia catalogue.'))
    scales, info = fit
    m = -2.5 * np.log10(np.array(scales))                       # + : the channel is too bright
    m -= m.mean()
    d, r = float(np.ptp(m)), float(np.ptp(m)) / limit('colour')
    nums = {'needed_scale_rgb': [round(float(s), 3) for s in scales], 'gaia_stars': info.get('n'),
            'spread_mag': d}
    if r < 1:
        return Result('colour', name, 'good', T_('Star colours agree with the Gaia catalogue.'),
                      level=level_of(r), numbers=nums)
    k = int(np.argmax(np.abs(m)))
    word = ((T_('too red'), T_('too green'), T_('too blue')) if m[k] > 0 else
            (T_('short of red'), T_('short of green'), T_('short of blue')))[k]
    return Result('colour', name, 'problem',
                  T_('Stars are {off} compared with {n} stars in the Gaia catalogue.', off=word, n=str(info.get('n'))),
                  T_('Run colour calibration on the stack before you stretch it.'),
                  level_of(r, 0.7), numbers=nums)


def check_bloat(b: Optional[Dict[str, Any]]) -> Result:
    name = T_('Star size')
    if b is None:
        return Result('bloat', name, 'unknown', T_('Too few bright, round stars to judge.'))
    nums = {'bright_star_disc_px': b['disc'], 'times_ordinary_star': b['ratio'], 'share_of_frame': b['cover']}
    r = min(b['ratio'] / limit('bloat'), b['cover'] / limit('bloat_cover'))
    if r < 1:
        return Result('bloat', name, 'good', T_('Bright stars are not swollen.'), level=level_of(r), numbers=nums)
    return Result('bloat', name, 'problem',
                  T_('Bright stars have swollen into discs {times} times as wide as the ordinary stars.',
                     times=f"{b['ratio']:.0f}"),
                  T_('Reduce the stars, or stretch them less than the rest of the picture.'),
                  level_of(r, 0.8), T_('A field with a few very bright stars always shows some of this.'), nums,
                  [('bloat', b['at'])])


def check_detail(d: Dict[str, Any]) -> Result:
    """Raw sessions: detail the two half-stacks disagree on."""
    name = T_('Real detail')
    bands = [b for b in d['bands'] if b['unreproduced_area'] is not None and b['claimed_fraction'] > 0.005]
    if not bands:
        return Result('detail', name, 'unknown', T_('No fine detail stands above the noise.'))
    b = max(bands, key=lambda x: x['unreproduced_area'])
    u = b['unreproduced_area']
    r = u / limit('unreproduced')
    nums = {x['band']: {'repeated': x['reproduced_area'], 'not_repeated': x['unreproduced_area']} for x in bands}
    if r < 1:
        return Result('detail', name, 'good', T_('Fine detail is real: both halves of your frames show it.'),
                      level=level_of(r), numbers=nums)
    return Result('detail', name, 'problem',
                  T_('{percent}% of the finest detail shows in only one half of your frames, so processing '
                     'probably made it.', percent=f'{100 * u:.0f}'),
                  T_('Turn down denoising or sharpening, or gather more frames.'),
                  level_of(r), numbers=nums, marks=[('detail', d.get('regions') or [])])


def steady_drift(t_min: np.ndarray, dy: np.ndarray, dx: np.ndarray) -> float:
    """Pixels per minute of the usual movement from one frame to the next. Not the session report's
    straight line: a telescope that re-pointed twice (400 and 270 px, Dumbbell 2026-09-01) read as
    53 px/min there, with round stars."""
    dt = np.diff(np.asarray(t_min, float))
    ok = dt > 0
    if ok.sum() < 5:
        return 0.0
    steps = np.array([np.diff(np.asarray(v, float))[ok] / dt[ok] for v in (dy, dx)])
    steps = steps[:, np.isfinite(steps).all(axis=0)]
    return float(math.hypot(*np.median(steps, axis=1))) if steps.shape[1] >= 5 else 0.0


def _drift_shows(px: float, q: Optional[Dict[str, Any]]) -> bool:
    """Whether the stars are trailed at least half as much as ``px`` of movement in one frame would
    trail them (M31 2026-12-13: 19.6 px foretold 3.6 times as long as wide, measured 3.7)."""
    if q is None:
        return False
    minor = q['fwhm'] * math.sqrt(1 - min(q['stretch'], 0.99)) / 2.3548
    expected = math.sqrt(1 + px * px / 12.0 / max(minor, 0.5) ** 2)
    return 1 / q['ratio'] - 1 >= 0.5 * (expected - 1)


def check_night(pic: Picture) -> List[Result]:
    """Raw sessions: the faults of the session itself, worst first, or one all-clear."""
    name = T_('How the night went')
    n = pic.night
    if not n:
        return []
    tab, trk, tr = n['table'], n['tracking'], n['trends']
    out: List[Result] = []

    def add(key, title, r, text, fix, nums, guess=''):
        if r >= 1:
            out.append(Result(key, title, 'problem', text, fix, level_of(r), guess, nums))
    t = tab['t_min']
    hours = float(t[-1] - t[0]) / 60.0 if len(t) else 0.0
    rej = dict(pic.rejected or {})
    kept = rej.pop('kept', 0)
    lost = sum(rej.values())
    if kept and lost:
        frac = lost / (kept + lost)
        add('lost', T_('Frames left out'), frac / limit('lost'),
            T_('{n} of {total} frames were too poor to use.', n=str(lost), total=str(kept + lost)),
            T_('See the frame report for the reasons. Wind, clouds and dew are the usual ones.'),
            {'left_out': rej, 'used': kept})
    if 'transparency_p10' in tr:
        p = tr['transparency_p10']
        a = np.asarray(tab['transparency'], float)
        bad = float(np.mean(a[np.isfinite(a)] < 0.75))
        add('haze', T_('Clouds'), limit('haze') / max(p, 1e-3),
            T_('Thin cloud or haze dimmed the stars by a quarter or more in {percent}% of the frames.',
               percent=f'{100 * bad:.0f}'),
            T_('Leave out the cloudy stretch and stack again.'), {'transparency_p10': p, 'share_of_frames': bad})

    def drift_of(y):
        """Change over the session of a robust straight line, over the median; and its r."""
        y = np.asarray(y, float)
        ok = np.isfinite(y) & np.isfinite(t)
        if ok.sum() < 12 or hours <= 0:
            return 0.0, 0.0
        thirds = np.array_split(y[ok][np.argsort(t[ok])], 3)
        d = float(np.median(thirds[2]) - np.median(thirds[0])) * 1.5
        c = float(np.corrcoef(t[ok], y[ok])[0, 1]) if np.std(y[ok]) > 0 else 0.0
        return d / max(float(np.median(y[ok])), 1e-9), c
    d, c = drift_of(tab['fwhm'])
    if d > 0 and c > 0.4:
        temp = abs(tr.get('fwhm_temp_corr', 0.0)) > 0.5
        add('focus', T_('Focus'), d / limit('focus'),
            T_('Stars grew {percent}% wider from the start to the end of the session, along with the temperature.',
               percent=f'{100 * d:.0f}') if temp else
            T_('Stars grew {percent}% wider from the start to the end of the session.', percent=f'{100 * d:.0f}'),
            T_('Refocus every hour or so, or when the temperature changes.'), {'width_change': d, 'correlation': c},
            '' if temp else T_('Worse seeing low in the sky does the same.'))
    d, c = drift_of(tab['background'])
    if abs(c) > 0.6:
        add('sky', T_('Sky brightness'), abs(d) / limit('sky_change'),
            T_('The sky got {percent}% brighter during the session.', percent=f'{100 * d:.0f}') if d > 0 else
            T_('The sky got {percent}% darker during the session.', percent=f'{-100 * d:.0f}'),
            T_('Check for the Moon, twilight, or the target sinking toward town glow, and drop the bright part.'),
            {'sky_change': d})
    exp = pic.exposure or 0.0
    if exp > 0 and pic.linear is not None:
        H, W = pic.linear.shape[:2]
        rot = abs(trk.get('rotation_deg_per_min', 0.0) or 0.0)
        smear = math.radians(rot * exp / 60.0) * math.hypot(H, W) / 2
        add('rotation', T_('Field rotation'), smear / limit('smear'),
            T_('The field turned enough to smear corner stars by {pixels} pixels in every frame.',
               pixels=f'{smear:.1f}'),
            '' if not smear > 0 else
            T_('Use the equatorial mode if your telescope has one, or expose for less than {seconds} s.',
               seconds=f'{exp / smear:.0f}') if pic.telescope in SEALED else
            T_('Improve the polar alignment, or expose for less than {seconds} s.', seconds=f'{exp / smear:.0f}'),
            {'deg_per_hour': rot * 60, 'corner_smear_px': smear})
        rate = steady_drift(t, tab['dy'], tab['dx'])
        move = rate * exp / 60.0
        add('drift', T_('Drift'), move / limit('smear'),
            T_('The target drifted {pixels} pixels during every frame.', pixels=f'{move:.1f}'),
            T_('Improve the polar alignment or turn on guiding. Shorter exposures also help.'),
            {'px_per_min': rate, 'px_per_frame': move})
    if out:
        return out
    return [Result('night', name, 'good',
                   T_('The night was steady: no clouds, focus change or drift worth fixing.'))]


# ---------------------------------------------------------------------------
# All together
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _network(offline: bool):
    """No request goes out inside the block when ``offline``; the process's own setting returns after."""
    from src import net_query
    before = net_query.is_offline()
    net_query.set_offline(before or offline)
    try:
        yield
    finally:
        net_query.set_offline(before)


def run_checks(pic: Picture) -> List[Result]:
    """Every check that applies, problems first (worst first), then good, then unknown.

    With both a linear stack and a finished picture, star shape and colour come from the stack and
    everything about the background and brightness from the picture people will look at."""
    stars_img = pic.linear if pic.linear is not None else pic.finished
    lum = stars_img.mean(axis=2, dtype=np.float32)
    from src.background import _pixel_noise_sigma
    st = cm.measure_stars(lum, float(_pixel_noise_sigma(lum)), pic.linear is None)
    q = cm.field_shape(st, lum.shape) if st is not None else None
    results = [check_edges(q, pic), check_round(q, pic)]
    shown = pic.main
    bl = cm.sky_blocks(shown)
    sky = cm.sky_level(shown, bl)
    clip = cm.clipping(shown) if pic.finished is not None else None
    results.append(check_gradient(cm.sky_gradient(bl), sky['noise'], pic))
    if pic.linear is not None and pic.finished is not None:
        bl_lin = cm.sky_blocks(pic.linear)
        results.append(check_noise(cm.sky_level(pic.linear, bl_lin), bl_lin, pic))
    else:
        results.append(check_noise(sky, bl, pic))
    with _network(pic.offline):
        results.append(check_star_colour(pic))
    if clip is not None:
        results += check_clipping(clip)
        results.append(check_sky_tint(sky))
        plum = shown.mean(axis=2, dtype=np.float32) if pic.linear is not None else lum
        results.append(check_bloat(cm.bloat(plum, q['fwhm']) if q is not None else None))
    if pic.detail:
        results.append(check_detail(pic.detail))
    results += check_night(pic)
    # The session shows why the stars are trailed: one fault, one finding
    trailed = next((r for r in results if r.key == 'round' and r.status == 'problem'), None)
    drift = next((r for r in results if r.key == 'drift'), None)
    if drift is not None and not _drift_shows(drift.numbers['px_per_frame'], q):
        results.remove(drift)
        drift = None
    if trailed is not None and drift is not None:
        drift.text = join(drift.text, trailed.text)
        drift.level = max(drift.level, trailed.level)
        drift.marks, drift.numbers = trailed.marks, {**drift.numbers, **trailed.numbers}
        results.remove(trailed)
    order = {'problem': 0, 'good': 1, 'unknown': 2}
    return sorted(results, key=lambda r: (order[r.status], -r.level if r.status == 'problem' else r.level))


def looks_finished(rgb: np.ndarray, header, ext: str) -> Tuple[bool, bool]:
    """(finished, sure) for a file that is not a JPEG or PNG. OriginStack's own linear FITS says
    so; other files are judged by how far the brightest star stands above the sky noise."""
    from src.stack_input import WARN_LINEAR_DYNAMIC, linear_dynamic
    if header is not None and bool(header.get('RAWSTACK', False)):
        return False, True
    dyn = linear_dynamic(rgb)
    sure = dyn > 4 * WARN_LINEAR_DYNAMIC or (ext not in ('.tif', '.tiff') and dyn > 2 * WARN_LINEAR_DYNAMIC)
    return dyn < WARN_LINEAR_DYNAMIC, sure


def load_picture(path: str, kind: str = 'auto', telescope: str = 'auto', offline: bool = False
                 ) -> Tuple[Picture, List[str]]:
    """The file as a ``Picture`` and notes for the report. Raises ``ValueError`` or ``OSError``
    with a reason the user can act on."""
    from src import stack_input
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    if not os.path.isfile(path):
        raise ValueError(f'{name}: no such file')
    notes: List[str] = []
    header, flipped = None, False
    if ext in PICTURE_EXTS:
        rgb, finished = read_picture(path), True
        if kind == 'linear':
            raise ValueError(T_('{name}: a JPEG or PNG is always a finished picture', name=name))
    elif not stack_input.is_stack_file(path):
        raise ValueError(T_('{name}: not a FITS, TIFF, XISF, JPEG or PNG file', name=name))
    else:
        rgb, header, depth8, in_session = _read_stack(path)
        if kind == 'auto':
            # the Origin's own stack in its session folder is linear, however shallow
            finished, sure = (False, True) if in_session else looks_finished(rgb, header, ext)
            finished = finished or depth8
            if not sure and not depth8:
                notes.append(T_('This file was taken for a finished picture, but that is a guess. If it is '
                                'wrong, check it again as the other kind.') if finished else
                             T_('This file was taken for a linear stack, but that is a guess. If it is '
                                'wrong, check it again as the other kind.'))
        else:
            finished = kind == 'finished'
        # Siril and others store the bottom row first; show the picture the way they do
        order = str(header.get('ROWORDER') or '').strip().upper()
        by_siril = 'siril' in str(header.get('PROGRAM') or header.get('CREATOR') or '').lower()
        flipped = ext not in ('.tif', '.tiff', '.xisf') and (order == 'BOTTOM-UP' or (by_siril and not order))
    if min(rgb.shape[:2]) < 200:
        raise ValueError(T_('{name}: too small to check ({width} x {height} pixels)', name=name,
                            width=str(rgb.shape[1]), height=str(rgb.shape[0])))
    if flipped:
        rgb = np.ascontiguousarray(rgb[::-1])
    fam = (telescope if telescope != 'auto' else
           'origin' if ext not in PICTURE_EXTS and in_session else telescope_family(header))
    pic = Picture(header=header, telescope=fam, offline=offline, flipped=flipped)
    if finished:
        t, b, lf, r = cm.trim_border(rgb)
        if (t, b, lf, r) != (0, rgb.shape[0], 0, rgb.shape[1]):
            rgb = np.ascontiguousarray(rgb[t:b, lf:r])
            notes.append(T_('The plain border around the picture was left out.'))
        pic.finished = rgb
        notes.append(T_('This is a finished picture. Processing hides the cause of some problems, so take the '
                        'advice on it as a hint.'))
    else:
        pic.linear = rgb
    if fam == 'unknown':
        notes.append(T_('The file does not name the telescope, so general limits were used.'))
    elif fam in ('seestar', 'dwarf'):
        notes.append(T_('The limits for a {telescope} are still general ones: too few pictures from it have '
                        'been measured.', telescope=SEALED[fam]))
    return pic, notes


def load_run_picture(picture_path: str, offline: bool = False) -> Tuple[Picture, List[str]]:
    """A finished picture of an OriginStack run together with the linear stack beside it
    (``<stem>.fits``), so star shape, noise and colour are read from the stack. The picture alone
    when there is no such stack or it has another size."""
    stack = os.path.splitext(picture_path)[0] + '.fits'
    pic, notes = load_picture(picture_path, offline=offline)
    if not os.path.isfile(stack):
        return pic, notes
    from src import fits_file as fits
    header = fits.getheader(stack)
    if not header.get('RAWSTACK', False):
        return pic, notes
    fam = telescope_family(header)
    finished = read_picture(picture_path)
    linear, header, _d8, _s = _read_stack(stack)
    if linear.shape != finished.shape:                # the picture was cropped or scaled
        return load_picture(picture_path, telescope=fam, offline=offline)
    return Picture(linear=linear, finished=finished, header=header, telescope=fam, offline=offline), []


def reason(exc: BaseException) -> str:
    """Why a file could not be checked, in the app's language where that text is ours."""
    return shown(exc.args[0]) if isinstance(exc, ValueError) and exc.args and isinstance(exc.args[0], str) else str(exc)


def read_picture(path: str) -> np.ndarray:
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ValueError('reading a JPEG or PNG needs Pillow (pip install Pillow)') from exc
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ('I;16', 'I;16B', 'I'):
            a = np.asarray(im).astype(np.float32)
            a = np.repeat(a[..., None], 3, axis=2)
            return a if a.max() > 255 else a * 257.0
        return np.asarray(im.convert('RGB')).astype(np.float32) * 257.0


def _read_stack(path: str):
    """(rgb on 0..65535, header, was 8-bit, is the Origin's own stack in its session) from a FITS, TIFF or XISF, stretched or not
    (``stack_input.load_stack_any`` refuses what is not linear)."""
    from src import stack_input as si
    low = path.lower()
    read = (si._read_tiff if low.endswith(('.tif', '.tiff')) else
            si._read_xisf if low.endswith('.xisf') else si._read_fits)
    data, header = read(path)
    rgb, _mono = si._to_hwc3(data, os.path.basename(path))
    bad = ~np.isfinite(rgb)
    if bad.all():
        raise ValueError(T_('{name}: the image holds no numbers', name=os.path.basename(path)))
    if bad.any():
        rgb = np.where(bad, np.float32(np.median(rgb[~bad])), rgb).astype(np.float32)
    if data.dtype == np.uint8:
        rgb = rgb * np.float32(257.0)
    elif np.issubdtype(data.dtype, np.floating) and float(rgb.max()) <= 1.5:
        rgb = rgb * np.float32(cm.FULL)
    in_session = (os.path.basename(low).startswith('finalstackedmaster')
                  and bool(si.position_hint(path, header)))
    return rgb, header, data.dtype == np.uint8, in_session


def write_checkup(pic: Picture, title: str, out_html: str, notes: Optional[List[str]] = None
                  ) -> List[Result]:
    """Run the checks, print the summary and write the report and its ``.json``."""
    from src.checkup_report import write_report
    results = run_checks(pic)
    write_report(results, pic, title, out_html, notes or [])
    print_summary(results)
    safe_print(f'  Report: {out_html}')
    return results


def print_summary(results: List[Result]) -> None:
    probs = [r for r in results if r.status == 'problem']
    safe_print('\n  Image check-up')
    if not probs:
        safe_print('    Nothing stands out that needs fixing.')
    for i, r in enumerate(probs[:3], 1):
        safe_print(f'    {i}. {r.text}')
        safe_print(f'       Fix: {r.fix}')
        if r.guess:
            safe_print(f'       Not certain: {r.guess}')
    good = [r.name.lower() for r in results if r.status == 'good']
    if good:
        safe_print(f"    Already good: {', '.join(good)}")


def checkup_after_run(args, linear: np.ndarray, finished_path: str, header, output_path: str) -> None:
    """``--checkup`` at the end of a run: the stack, the picture saved from it, and what the run
    learned (``args._checkup_night``, ``_checkup_detail``, ``_checkup_rejected``). A diagnostic:
    a failure is reported and never costs the stack."""
    from src.models import RunCancelled
    try:
        fam = telescope_family(header)
        finished = read_picture(finished_path) if os.path.isfile(finished_path) else None
        if finished is not None and finished.shape != linear.shape:
            finished = None                       # another crop or scale: one frame of reference only
        pic = Picture(linear=linear, finished=finished, header=header, telescope=fam,
                      night=getattr(args, '_checkup_night', None),
                      detail=getattr(args, '_checkup_detail', None),
                      exposure=getattr(args, '_checkup_exposure', None),
                      rejected=getattr(args, '_checkup_rejected', None),
                      offline=bool(getattr(args, 'offline', False)))
        write_checkup(pic, os.path.basename(output_path), os.path.splitext(output_path)[0] + '_checkup.html')
    except RunCancelled:
        raise
    except Exception as exc:
        safe_print(f'  WARNING: the image check-up failed: {exc}')
        _log.debug('check-up failed', exc_info=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='originstack.py checkup',
        description='Measure a picture and report the three things most worth fixing. Nothing is uploaded.')
    p.add_argument('path', help='A linear stack (FITS, TIFF, XISF), a finished picture (JPEG, PNG), or a '
                                'folder of raw frames, which is stacked first')
    p.add_argument('-o', '--output', help='Report file (default: <name>_checkup.html beside the image). For a '
                                          'folder: the stack to write')
    p.add_argument('--kind', choices=('auto', 'linear', 'finished'), default='auto',
                   help='Whether the file is a linear stack or a finished picture (default: work it out)')
    p.add_argument('--telescope', choices=('auto',) + TELESCOPES, default='auto',
                   help='The telescope, for the limits and the advice (default: from the file)')
    p.add_argument('--offline', action='store_true',
                   help='No network: star colours are compared with Gaia only if the stars are cached')
    return p


def run_checkup_cli(argv=None) -> Optional[List[str]]:
    """The ``checkup`` subcommand. For a folder, returns the arguments of the stacking run that
    ends with the check-up; else does the work and returns None."""
    args = build_parser().parse_args(argv)
    if os.path.isdir(args.path):
        run = ['-d', args.path, '--checkup'] + (['-o', args.output] if args.output else [])
        return run + (['--offline'] if args.offline else [])
    out = args.output or os.path.splitext(args.path)[0] + '_checkup.html'
    if os.path.splitext(out)[1].lower() not in ('.html', '.htm'):
        raise ValueError(f'{out}: the report is a web page, so its name must end in .html')
    safe_print(f'  Checking {os.path.basename(args.path)}...')
    pic, notes = load_picture(args.path, args.kind, args.telescope, args.offline)
    write_checkup(pic, os.path.basename(args.path), out, notes)
    for x in notes:
        safe_print(f'  Note: {x}')
    if pic.telescope == 'unknown' or any('guess' in x for x in notes):
        safe_print('  --telescope and --kind say what the file does not.')
    return None
