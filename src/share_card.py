"""``--share-card``: a copy of the finished picture with a caption strip under it.

Writes ``<stem>_share.jpg`` beside the preview JPEG: the picture unchanged, then a dark
strip with the target's name, the details of the shot (date, exposure, telescope, focal
length, ISO or gain, filter), a line of the user's own (``--share-text``) and "Processed
with OriginStack". Every value comes from the stack's FITS header (or, for planetary
video, from the run itself); a value the header does not hold is left out, never guessed.
The observing site is never printed: posting it would give away where the user lives.
The plain preview JPEG is not touched.

Off by default. The desktop app can also switch it on for a finished picture
(``UIEvents.set_share``). Only Pillow is needed; without it nothing is written.
"""
from __future__ import annotations

import datetime
import logging
import math
import os
from typing import List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # optional dependency (OS002)
    Image = ImageDraw = ImageFont = None

_log = logging.getLogger("originstack")

CREDIT = 'Processed with OriginStack'
# Strip height as a fraction of the picture's height, and its floor in pixels.
_STRIP_FRAC = 0.09
_STRIP_MIN = 56
_BG = (14, 16, 20)
_TITLE = (240, 240, 240)
_DETAIL = (170, 176, 186)
_TEXT_MAX = 160
_SEP = '  \u00b7  '
# How the Origin names its optics in TELESCOP; readers of a forum know the product's name.
_SCOPE_NAMES = {'rasa6': 'Celestron Origin', 'origin': 'Celestron Origin'}
# System fonts for what Pillow's own font lacks: accented letters first, then Chinese, Japanese...
_WIDE_FONTS = ('segoeui.ttf', 'DejaVuSans.ttf', 'Arial.ttf', 'msyh.ttc', 'YuGothM.ttc',
               'PingFang.ttc', 'Hiragino Sans GB.ttc', 'Arial Unicode.ttf',
               'NotoSansCJK-Regular.ttc')


def share_path(preview_path: str) -> str:
    return os.path.splitext(preview_path)[0] + '_share.jpg'


def format_exposure(seconds: Optional[float]) -> Optional[str]:
    """``'2 h 05 min'``, ``'41 min'`` or ``'45 s'`` for a total exposure in seconds."""
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return None
    if not s > 0:
        return None
    if s < 120:
        return f'{s:.0f} s'
    m = int(round(s / 60.0))
    if m < 60:
        return f'{m} min'
    return f'{m // 60} h {m % 60:02d} min'


def _clean(value, limit: int = 60) -> Optional[str]:
    if value is None:
        return None
    text = ' '.join(str(value).split())
    return text[:limit] if text else None


def _number(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _exposure_text(get) -> Optional[str]:
    """``'34 x 20 s (11 min)'``; ``'11 min (34 frames)'`` when the sub length does not
    account for the total (sessions of different lengths merged)."""
    total = _number(get('TOTEXP')) or _number(get('INTGTIME'))
    text = format_exposure(total)
    n, sub = _number(get('NFRAMES')), _number(get('EXPTIME'))
    if not text or not n or n < 1:
        return text
    if sub and sub > 0 and abs(n * sub - total) <= 0.01 * total:
        return f'{int(n)} x {sub:g} s ({text})'
    return f'{text} ({int(n)} frames)'


def _date_text(get) -> Optional[str]:
    """The night's date, or the first and last when the frames span more than one night."""
    def day(key):
        text = _clean(get(key))
        try:
            return datetime.date.fromisoformat(text[:10]) if text else None
        except ValueError:
            return None
    first = day('DATEFRST') or day('DATE-OBS')
    last = day('DATELAST')
    if first and last and (last - first).days > 1:      # one night can end on the next date
        return f'{first} to {last}'
    return str(first) if first else None


def details_from_header(header, args=None) -> Tuple[Optional[str], List[Tuple[str, str]]]:
    """``(title, [(label, text), ...])`` of the shot from a stack's FITS header: the target
    (``OBJECT``, else the run's inferred name) and what the header holds about the shot."""
    get = header.get if header is not None else (lambda _k, _d=None: None)
    title = _clean(get('OBJECT')) or _clean(getattr(args, '_inferred_target', None))
    out: List[Tuple[str, str]] = []

    def add(label: str, text: Optional[str]) -> None:
        if text:
            out.append((label, text))
    add('Date', _date_text(get))
    add('Exposure', _exposure_text(get))
    scope = _clean(get('TELESCOP')) or _clean(get('INSTRUME'))
    add('Telescope', _SCOPE_NAMES.get(scope.lower(), scope) if scope else None)
    focal = _number(get('FOCALLEN'))
    add('Focal length', f'{focal:.0f} mm' if focal and focal >= 1 else None)
    iso, gain = _number(get('ISO')), _number(get('GAIN'))
    if iso and iso > 0:
        add('Sensitivity', f'ISO {iso:g}')
    elif gain is not None and gain >= 0:
        add('Sensitivity', f'gain {gain:g}')
    flt = _clean(get('FILTER'))
    if flt and flt.lower() not in ('none', 'no filter', 'n/a', 'unknown'):
        add('Filter', flt if 'filter' in flt.lower() else f'{flt} filter')
    if getattr(args, '_survey_fusion', None):    # --deconvolve survey: say so wherever it is shown
        add('Note', 'includes Pan-STARRS survey detail')
    return title, out


def lines_from_header(header, args=None) -> tuple:
    """``(title, details)`` for the caption strip: the texts of ``details_from_header`` and
    the credit."""
    title, fields = details_from_header(header, args)
    return title, [text for _label, text in fields] + [CREDIT]


def post_text(title: Optional[str], fields: Sequence[Tuple[str, str]],
              text: Optional[str] = None) -> str:
    """The same details as plain text, one per line, to paste into a post."""
    lines = [title] if title else []
    lines += [f'{label}: {value}' for label, value in fields]
    own = _clean(text, _TEXT_MAX)
    return '\n'.join(lines + ([own] if own else []) + [CREDIT])


def _lacks(font, text: str) -> bool:
    """Whether ``font`` draws its missing-character box for any character of ``text``."""
    odd = {c for c in text if ord(c) > 0x7E}
    if not odd:
        return False
    box = bytes(font.getmask('\uffff'))
    return any(bytes(font.getmask(c)) == box for c in odd)


def _font(size: int, text: str = ''):
    """Pillow's own font, or a system font when that one lacks a character of ``text``."""
    size = max(8, int(size))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:          # Pillow without size support: the small bitmap font
        return ImageFont.load_default()
    if not _lacks(font, text):
        return font
    for name in _WIDE_FONTS:
        try:
            wide = ImageFont.truetype(name, size)
        except OSError:
            continue
        if not _lacks(wide, text):
            return wide
    return font


def _fit_font(draw, text: str, size: int, max_width: int):
    font = _font(size, text)
    while size > 9 and draw.textlength(text, font=font) > max_width:
        size = int(size * 0.9)
        font = _font(size, text)
    return font


def _wrap(draw, parts: Sequence[str], size: int, max_width: int) -> List[str]:
    """``parts`` joined by dots, on as many lines as they need at this font size."""
    lines: List[str] = []
    for part in parts:
        joined = f'{lines[-1]}{_SEP}{part}' if lines else part
        if lines and draw.textlength(joined, font=_font(size, joined)) <= max_width:
            lines[-1] = joined
        else:
            lines.append(part)
    return lines


def add_caption(img, title: Optional[str], details: Sequence[str], text: Optional[str] = None):
    """The picture with a caption strip appended below it (a new PIL image): the title, the
    details (wrapped when the picture is narrow) and the user's own line ``text``."""
    w, h = img.size
    unit = max(_STRIP_MIN, int(round(h * _STRIP_FRAC)))
    pad = max(8, unit // 6)
    max_w = w - 2 * pad
    measure = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    small = max(9, int(unit * 0.24))
    rows = [(title, int(unit * 0.36), _TITLE)] if title else []
    rows += [(line, small, _DETAIL)
             for line in _wrap(measure, [d for d in details if d], small, max_w)]
    own = _clean(text, _TEXT_MAX)
    if own:
        rows.append((own, small, _TITLE))
    heights = [int(round(size * 1.25)) for _t, size, _c in rows]
    strip = max(unit, sum(heights) + 2 * (unit // 9))
    out = Image.new('RGB', (w, h + strip), _BG)
    out.paste(img.convert('RGB'), (0, 0))
    draw = ImageDraw.Draw(out)
    y = h + (strip - sum(heights)) // 2
    for (line, size, colour), row_h in zip(rows, heights):
        draw.text((pad, y + row_h // 2), line, fill=colour, anchor='lm',
                  font=_fit_font(measure, line, size, max_w))
        y += row_h
    return out


def write_share_card(preview_path: str, title: Optional[str],
                     details: Sequence[str], text: Optional[str] = None) -> Optional[str]:
    """Write ``<stem>_share.jpg`` from the preview JPEG at ``preview_path``. Returns
    the path, or None when there is no preview or no Pillow."""
    if Image is None or not os.path.isfile(preview_path):
        return None
    out_path = share_path(preview_path)
    with Image.open(preview_path) as img:
        card = add_caption(img, title, details, text)
    tmp = out_path + '.tmp'
    card.save(tmp, format='JPEG', quality=92, subsampling=0)
    os.replace(tmp, out_path)
    return out_path


def _output_header(preview_path: str):
    """The FITS header written beside the preview (same stem), or None."""
    from src import fits_file as fits
    stem = os.path.splitext(preview_path)[0]
    for ext in ('.fits', '.fit', '.fts'):
        path = stem + ext
        if os.path.isfile(path):
            try:
                return fits.getheader(path)
            except Exception:
                _log.debug("share card: no header from %s", path, exc_info=True)
    return None


def details_for_stack(preview_path: str, args) -> Tuple[Optional[str], List[Tuple[str, str]]]:
    """``details_from_header`` for the picture at ``preview_path``: from the input stack's
    header with ``--from-stack`` (which writes no FITS), else from the FITS beside it."""
    header = getattr(args, '_stack_header', None)
    if header is None:
        header = _output_header(preview_path)
    return details_from_header(header, args)


def share_card_for_stack(preview_path: str, args) -> Optional[str]:
    """``--share-card`` after a stack's preview is written."""
    title, fields = details_for_stack(preview_path, args)
    return write_share_card(preview_path, title, [t for _label, t in fields] + [CREDIT],
                            getattr(args, 'share_text', None))
