"""The check-up as one web page: at most three findings with a small marked picture each, what is
already good, what could not be checked, and the numbers behind a "show the measurements" fold.

One self-contained file (pictures inside, no scripts, nothing loaded from elsewhere), so it can be
mailed or opened offline. ``<stem>_checkup.json`` holds the same results for other programs. Without
Pillow the page has no pictures.
"""
from __future__ import annotations

import base64
import html
import io
import json
import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import checkup_measure as cm
from src.i18n import T_, _, current_language, shown

try:
    from PIL import Image, ImageDraw
except ImportError:  # optional dependency (OS002)
    Image = ImageDraw = None

_log = logging.getLogger("originstack")

TOP = 3
_MARK = (255, 159, 28)
_CSS = """
:root{--bg:#fbfaf8;--ink:#1d2126;--dim:#5c6570;--line:#dedbd5;--mark:#a85a00;--good:#2c6e49}
@media(prefers-color-scheme:dark){:root{--bg:#14171b;--ink:#e6e4df;--dim:#9aa3ad;--line:#2d333a;--mark:#ffb04d;--good:#7cc79b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 system-ui,"Segoe UI",sans-serif}
main{max-width:760px;margin:0 auto;padding:40px 20px 64px}h1{font-size:28px;line-height:1.2;margin:0}
h2{font-size:20px;margin:44px 0 12px}h3{font-size:20px;line-height:1.35;margin:0 0 6px}
.file{color:var(--dim);margin:4px 0 24px;overflow-wrap:anywhere}img{display:block;max-width:100%;height:auto;border-radius:4px}
ol{list-style:none;margin:0;padding:0}ol>li{padding:26px 0;border-top:1px solid var(--line)}
p{margin:0 0 10px}.fix b{color:var(--mark)}.dim{color:var(--dim);font-size:15px}figure{margin:14px 0 0}
figcaption{color:var(--dim);font-size:14px;margin-top:6px}ul{margin:0;padding-left:20px}li{margin:5px 0}
.good li::marker{content:"\\2713  ";color:var(--good)}details{margin-top:44px;border-top:1px solid var(--line);padding-top:18px}
summary{cursor:pointer;font-weight:600}.t{overflow-x:auto}table{border-collapse:collapse;font-size:14px;margin:12px 0;width:100%}
td,th{text-align:left;vertical-align:top;padding:5px 12px 5px 0;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
"""


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------

def display_image(pic) -> np.ndarray:
    """(H, W, 3) uint8 to show: the finished picture as it is, a linear stack with a quick
    stretch (each colour's sky set to the same dark grey)."""
    if pic.finished is not None:
        return np.clip(pic.finished / cm.LEVEL + 0.5, 0, 255).astype(np.uint8)
    a = pic.linear
    out = np.empty(a.shape, np.uint8)
    for k in range(3):
        c = a[::4, ::4, k]
        med = float(np.median(c))
        s = max(1.4826 * float(np.median(np.abs(c - med))), 1e-6)
        x = np.clip((a[..., k] - (med - 2.5 * s)) / max(float(np.percentile(c, 99.9)) - med + 2.5 * s, 1e-6), 0, 1)
        g = min(max(2.5 * s / max(float(np.percentile(c, 99.9)) - med + 2.5 * s, 1e-6), 1e-4), 0.5)
        t = 0.15                                    # midtones transfer: g -> t
        m = g * (t - 1) / (2 * g * t - t - g)
        out[..., k] = 255 * np.clip((m - 1) * x / ((2 * m - 1) * x - m), 0, 1)
    return out


def _crop(img: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
    H, W = img.shape[:2]
    size = min(size, H, W)
    x0 = int(min(max(cx - size / 2, 0), W - size))
    y0 = int(min(max(cy - size / 2, 0), H - size))
    return img[y0:y0 + size, x0:x0 + size]


def _lift(crop: np.ndarray, gain: float = 3.0) -> np.ndarray:
    """A faint crop made visible: its own dark level at black, brightness times ``gain``."""
    lo = np.percentile(crop, 1)
    return np.clip((crop.astype(np.float32) - lo) * gain, 0, 255).astype(np.uint8)


def _star_tile(crop: np.ndarray) -> np.ndarray:
    """A star with its own peak at white, so its shape shows and not only a burnt disc."""
    sky = np.median(crop, axis=(0, 1))
    n = crop.shape[0] // 4
    top = float((crop - sky)[n:-n, n:-n].max())
    return (255 * np.sqrt(np.clip((crop - sky) / max(top, 1e-6), 0, 1))).astype(np.uint8)


def _uri(im) -> str:
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=86, subsampling=0)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def _star_near(pic, x: float, y: float, reach: float) -> Tuple[float, float]:
    """The brightest unclipped spot within ``reach`` px of (x, y): somewhere to look at a star."""
    src = pic.linear if pic.linear is not None else pic.finished
    H, W = src.shape[:2]
    y0, y1 = int(max(y - reach, 0)), int(min(y + reach, H))
    x0, x1 = int(max(x - reach, 0)), int(min(x + reach, W))
    from scipy import ndimage
    b = ndimage.uniform_filter(src[y0:y1, x0:x1].mean(axis=2), 3)
    b[b > 0.8 * float(src.max())] = 0
    i, j = np.unravel_index(int(np.argmax(b)), b.shape)
    return x0 + j, y0 + i


def _panel(tiles: Sequence[np.ndarray], cols: int, px: int):
    """Tiles side by side, each enlarged to ``px`` without smoothing. What they are is said in the
    caption: Pillow's own font has no Japanese or Chinese letters."""
    im = Image.new('RGB', (cols * (px + 6) - 6, px), (20, 23, 27))
    for n, t in enumerate(tiles[:cols]):
        im.paste(Image.fromarray(t).resize((px, px), Image.NEAREST), (n * (px + 6), 0))
    return im


def _small(img: np.ndarray, long_side: int):
    im = Image.fromarray(img)
    im.thumbnail((long_side, long_side), Image.LANCZOS)
    return im


def _arrow(d, x0, y0, x1, y1) -> None:
    d.line((x0, y0, x1, y1), fill=_MARK, width=5)
    a = math.atan2(y1 - y0, x1 - x0)
    for s in (2.6, -2.6):
        d.line((x1, y1, x1 + 22 * math.cos(a + s), y1 + 22 * math.sin(a + s)), fill=_MARK, width=5)


def figure(kind: str, data: Any, pic, img: np.ndarray, width_px: float) -> Optional[Tuple[Any, str]]:
    """(PIL image, caption) for one mark, or None."""
    H, W = img.shape[:2]
    if kind in ('corners', 'stars'):
        size = int(min(max(14 * width_px, 48), min(H, W) / 3))
        mx, my = 0.10 * W, 0.10 * H
        reach = max(0.09 * min(H, W), size / 2)
        spots = [(mx, my), (W - mx, my), (W / 2, H / 2), (mx, H - my), (W - mx, H - my)]
        src = pic.linear if pic.linear is not None else pic.finished
        tiles = [_star_tile(_crop(src, *_star_near(pic, x, y, reach), size)) for x, y in spots]
        return _panel(tiles, 5, 144), T_(
            'One star each from the top left, top right, middle, bottom left and bottom right. Each crop is '
            '{size} pixels across.', size=str(size))
    if kind == 'gradient':
        bl = cm.sky_blocks(pic.main)
        m = bl['med'] - np.percentile(bl['med'][bl['keep']], 2, axis=0)
        top = max(float(np.percentile(m[bl['keep']], 98)), 1e-6)
        im = Image.fromarray(np.clip(200 * m / top, 0, 255).astype(np.uint8))
        w = 700
        im = im.resize((w, round(w * m.shape[0] / m.shape[1])), Image.BICUBIC)
        dx, dy = data
        r = 0.3 * min(im.size)
        c = (im.size[0] / 2, im.size[1] / 2)
        _arrow(ImageDraw.Draw(im), c[0] - r * dx, c[1] - r * dy, c[0] + r * dx, c[1] + r * dy)
        return im, T_('The background alone, with its contrast turned up. The arrow points to the bright side.')
    if kind == 'sky':
        bl = cm.sky_blocks(pic.main)
        lum = np.where(bl['keep'], bl['lum'], np.inf)
        i, j = np.unravel_index(int(np.argmin(lum)), lum.shape)
        b, (oy, ox) = bl['block'], bl['origin']
        t = _crop(img, ox + (j + 0.5) * b, oy + (i + 0.5) * b, 120)
        return _panel([t, _lift(t)], 2, 300), T_(
            'A patch of the darkest sky, 120 pixels across: as it is, and brightened.')
    if kind == 'white' and data is not None:
        size = int(min(max(8 * width_px, 160), min(H, W)))
        t = _crop(img, data[0], data[1], size)
        m = t.copy()
        m[(t >= 254).all(axis=2)] = (255, 40, 40)
        return _panel([t, m], 2, 300), T_(
            'The largest burnt patch, {size} pixels across: as it is, and with pure white marked red.', size=str(size))
    if kind == 'black':
        m = img.copy()
        m[(img < 1).all(axis=2)] = (40, 90, 220)
        return _small(m, 700), T_('Pure black marked blue.')
    if kind == 'tint':
        im = Image.new('RGB', (460, 90), (20, 23, 27))
        d = ImageDraw.Draw(im)
        v = np.array(data)
        k = 110 / max(v.max(), 1)
        for n, col in enumerate((v * k, np.full(3, v.mean() * k))):
            d.rectangle((n * 232, 0, n * 232 + 227, 90), fill=tuple(int(min(x, 255)) for x in col))
        return im, T_('Your sky, brightened, and beside it a neutral grey.')
    if kind == 'bloat' and data:
        size = int(min(max(30 * width_px, 120), min(H, W) / 2))
        return (_panel([_crop(img, x, y, size) for x, y in data[:3]], 3, 220),
                T_('The largest stars. Each crop is {size} pixels across.', size=str(size)))
    if kind == 'detail' and data:
        return (_panel([_crop(img, r['x'], r['y'], 120) for r in data[:3]], 3, 220),
                T_('Where the two halves of your frames disagree most. Each crop is 120 pixels across.'))
    return None


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def _plain(v: Any) -> Any:
    """``v`` as JSON can hold it: numpy types to Python's, NaN to null, floats to 4 figures."""
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    if isinstance(v, (float, np.floating)):
        return float(f'{float(v):.4g}') if math.isfinite(v) else None
    return v


def _cell(v: Any) -> str:
    v = _plain(v)
    if isinstance(v, list) and v and isinstance(v[0], list):
        return '<br>'.join(html.escape('  '.join('-' if x is None else f'{x:g}' for x in row)) for row in v)
    if isinstance(v, dict):
        return '<br>'.join(f'{html.escape(str(k))}: {_cell(x)}' for k, x in v.items())
    if isinstance(v, list):
        return html.escape(', '.join('-' if x is None else str(x) for x in v))
    return '-' if v is None else html.escape(str(v))


Figure = Tuple[Any, str]                      # (PIL image, caption)


def draw_figures(results: List[Any], pic) -> Tuple[Optional[Figure], Dict[str, List[Figure]]]:
    """The whole picture and, per check key, the marked crops of the first ``TOP`` problems; for
    the page and the desktop window. ``(None, {})`` without Pillow."""
    if Image is None:
        return None, {}
    img = display_image(pic)
    width = next((r.numbers['width_px'] for r in results if 'width_px' in r.numbers), 4.0)
    whole = (_small(img, 1000), '' if pic.finished is not None else
             T_('Brightened here so you can see it. The file is not changed.'))
    crops: Dict[str, List[Figure]] = {}
    for r in [r for r in results if r.status == 'problem'][:TOP]:
        for kind, data in r.marks:
            try:
                f = figure(kind, data, pic, img, width)
                if f is not None:
                    crops.setdefault(r.key, []).append(f)
            except Exception as exc:                  # a crop is an extra: the words stand alone
                _log.debug('check-up picture %s: %s', kind, exc, exc_info=True)
    return whole, crops


def render_html(results: List[Any], figures: Tuple[Optional[Figure], Dict[str, List[Figure]]], title: str,
                notes: Sequence[str]) -> str:
    """The page in the current language (``i18n``); the names of the measurements stay English, as in
    the ``.json``."""
    def esc(s: str) -> str:
        return html.escape(shown(s))
    fix_before, fix_after = (html.escape(x) for x in _('Fix: {advice}').split('{advice}'))
    probs = [r for r in results if r.status == 'problem']
    whole, crops = figures

    def picture(im, caption: str, alt: str) -> str:
        cap = f'<figcaption>{esc(caption)}</figcaption>' if caption else ''
        return f'<figure><img src="{_uri(im)}" alt="{esc(alt)}">{cap}</figure>'
    h = ['<!DOCTYPE html><html lang="' + current_language().replace('_', '-') + '"><head><meta charset="utf-8">'
         '<meta name="viewport" content="width=device-width,initial-scale=1">'
         f'<title>{esc(_("Image check-up"))}: {esc(title)}</title><style>{_CSS}</style></head><body><main>'
         f'<h1>{esc(_("Image check-up"))}</h1><p class="file">{esc(title)}</p>']
    if whole is not None:
        h.append(picture(whole[0], whole[1], _('The picture that was checked')))
    if probs:
        n = min(len(probs), TOP)
        h.append(f"<h2>{esc(_('What to fix first') if n > 1 else _('What to fix'))}</h2><ol>")
        for r in probs[:TOP]:
            h.append(f'<li><h3>{esc(r.text)}</h3><p class="fix"><b>{fix_before.strip()}</b> '
                     f'{esc(r.fix)}{fix_after}</p>')
            if r.guess:
                h.append(f'<p class="dim">{esc(_("Not certain: {reason}", reason=shown(r.guess)))}</p>')
            h += [picture(im, caption, r.name) for im, caption in crops.get(r.key, ())]
            h.append('</li>')
        h.append('</ol>')
    else:
        h.append(f"<h2>{esc(_('Nothing stands out that needs fixing'))}</h2>")
    good = [r for r in results if r.status == 'good']
    if good:
        h.append(f'<h2>{esc(_("Already good"))}</h2><ul class="good">' + ''.join(f'<li>{esc(r.text)}</li>' for r in good) + '</ul>')
    if probs[TOP:]:
        h.append(f'<h2>{esc(_("Can wait"))}</h2><ul>' + ''.join(f'<li>{esc(r.text)} {esc(r.fix)}</li>' for r in probs[TOP:]) + '</ul>')
    unknown = [r for r in results if r.status == 'unknown']
    if unknown:
        h.append(f'<h2>{esc(_("Not checked"))}</h2><ul class="dim">'
                 + ''.join(f'<li>{esc(r.name)}: {esc(r.text)}</li>' for r in unknown) + '</ul>')
    if notes:
        h.append(f'<h2>{esc(_("About this check"))}</h2>' + ''.join(f'<p class="dim">{esc(x)}</p>' for x in notes))
    h.append(f'<details><summary>{esc(_("Show the measurements"))}</summary><p class="dim">'
             + esc(_('A finding needs a level of 1 or more. The level is 1 at the limit.')) + '</p><div class="t"><table>')
    for r in results:
        rows = ''.join(f"<tr><td>{esc(k.replace('_', ' '))}</td><td>{_cell(v)}</td></tr>" for k, v in r.numbers.items())
        if rows:
            h.append(f'<tr><th>{esc(r.name)}</th><th>{esc(T_("Level {level}", level=format(r.level, ".2f")))}</th></tr>{rows}')
    h.append('</table></div></details></main></body></html>')
    return ''.join(h)


def report_data(results: List[Any], pic, title: str, notes: Sequence[str]) -> Dict[str, Any]:
    """What the ``.json`` holds."""
    from src.utils import read_version
    return {'image': title, 'version': read_version(), 'telescope': pic.telescope,
            'kind': 'linear and finished' if pic.linear is not None and pic.finished is not None
            else 'linear' if pic.linear is not None else 'finished', 'notes': list(notes),
            'results': [{'check': r.key, 'name': r.name, 'status': r.status, 'level': round(float(r.level), 3),
                         'text': r.text, 'fix': r.fix, 'uncertain': r.guess, 'measured': _plain(r.numbers)}
                        for r in results]}


def save_report(path: str, page: str, data: Dict[str, Any]) -> None:
    """Write the page to ``path`` and the ``.json`` beside it."""
    from src.utils import atomic_path
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for p, text in ((path, page), (os.path.splitext(path)[0] + '.json', json.dumps(data, indent=2))):
        with atomic_path(p) as tmp:
            with open(tmp, 'w', encoding='utf-8') as fh:
                fh.write(text)


def write_report(results: List[Any], pic, title: str, path: str, notes: Sequence[str]) -> None:
    save_report(path, render_html(results, draw_figures(results, pic), title, notes),
                report_data(results, pic, title, notes))
