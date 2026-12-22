"""``--share-card``: a copy of the finished picture with a caption strip under it.

Writes ``<stem>_share.jpg`` beside the preview JPEG: the picture unchanged, then a dark
strip with the target's name on one line and, on the next, the date, the total
exposure, the telescope and "Processed with OriginStack". Every value comes from the
output FITS header (or, for planetary video, from the run itself); a value the header
does not hold is left out, never guessed. The plain preview JPEG is not touched.

Off by default. Only Pillow is needed; without it nothing is written.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Sequence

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


def _clean(value) -> Optional[str]:
    if value is None:
        return None
    text = ' '.join(str(value).split())
    return text[:60] if text else None


def lines_from_header(header, args=None) -> tuple:
    """``(title, details)`` from an output FITS header: the target (``OBJECT``, else the
    run's inferred name), and the date, total exposure, telescope and credit."""
    get = header.get if header is not None else (lambda _k, _d=None: None)
    title = _clean(get('OBJECT')) or _clean(getattr(args, '_inferred_target', None))
    date = _clean(get('DATE-OBS'))
    details: List[str] = []
    if date and date[:4].isdigit() and not date.startswith('0'):
        details.append(date[:10])
    exp = format_exposure(get('TOTEXP') or get('INTGTIME'))
    nframes = get('NFRAMES')
    if exp and nframes:
        try:
            exp = f'{exp} ({int(nframes)} frames)'
        except (TypeError, ValueError):
            _log.debug("share card: NFRAMES %r is not a number", nframes)
    if exp:
        details.append(exp)
    scope = _clean(get('TELESCOP')) or _clean(get('INSTRUME'))
    if scope:
        details.append(scope)
    details.append(CREDIT)
    return title, details


def _font(size: int):
    try:
        return ImageFont.load_default(size=max(8, int(size)))
    except TypeError:          # Pillow without size support: the small bitmap font
        return ImageFont.load_default()


def _fit_font(draw, text: str, size: int, max_width: int):
    font = _font(size)
    while size > 9 and draw.textlength(text, font=font) > max_width:
        size = int(size * 0.9)
        font = _font(size)
    return font


def add_caption(img, title: Optional[str], details: Sequence[str]):
    """The picture with a caption strip appended below it (a new PIL image)."""
    w, h = img.size
    strip = max(_STRIP_MIN, int(round(h * _STRIP_FRAC)))
    out = Image.new('RGB', (w, h + strip), _BG)
    out.paste(img.convert('RGB'), (0, 0))
    draw = ImageDraw.Draw(out)
    pad = max(8, strip // 6)
    detail_text = '  \u00b7  '.join(d for d in details if d)
    max_w = w - 2 * pad
    if title:
        tf = _fit_font(draw, title, int(strip * 0.36), max_w)
        df = _fit_font(draw, detail_text, int(strip * 0.24), max_w)
        draw.text((pad, h + pad), title, fill=_TITLE, font=tf)
        draw.text((pad, h + strip - pad), detail_text, fill=_DETAIL, font=df, anchor='ls')
    else:
        df = _fit_font(draw, detail_text, int(strip * 0.30), max_w)
        draw.text((pad, h + strip // 2), detail_text, fill=_DETAIL, font=df, anchor='lm')
    return out


def write_share_card(preview_path: str, title: Optional[str],
                     details: Sequence[str]) -> Optional[str]:
    """Write ``<stem>_share.jpg`` from the preview JPEG at ``preview_path``. Returns
    the path, or None when there is no preview or no Pillow."""
    if Image is None or not os.path.isfile(preview_path):
        return None
    out_path = share_path(preview_path)
    with Image.open(preview_path) as img:
        card = add_caption(img, title, details)
    tmp = out_path + '.tmp'
    card.save(tmp, format='JPEG', quality=92)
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


def share_card_for_stack(preview_path: str, args) -> Optional[str]:
    """``--share-card`` after a stack's preview is written: caption from the output
    FITS header beside it."""
    title, details = lines_from_header(_output_header(preview_path), args)
    return write_share_card(preview_path, title, details)
