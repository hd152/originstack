"""Generate OriginStack's icon and logo, and every copy of them in the repository.

The artwork is produced from code rather than committed as an opaque binary,
so it can be re-rendered at any size, tweaked in one place, and diffed
meaningfully.

    python tools/make_icon.py [--sheet FILE]

Writes:
    packaging/icon.ico          multi-resolution app icon (16-256 px)
    packaging/msix/Assets/      Microsoft Store tiles
    assets/icon.png             the mark alone, 512 px
    assets/logo.png, logo-dark.png      mark + wordmark for light / dark pages
    docs/img/                   the website's favicon, logo and header images
    packaging/siril/OriginStack.py      the Siril script's window icon, as text inside it

``--sheet`` also writes a contact sheet: each icon size on light and dark.
Look at 16 and 32 px there before committing a change.

Design: a galaxy that starts as coarse blocks on the left and sharpens to a
clear picture on the right, which is what stacking does to a night of frames.
The galaxy is computed, not a photograph. Block edges fall on a 1/8, 1/16,
1/32 ... grid of the tile, so they land on whole pixels at the 16, 32, 64, 128
and 256 px sizes. Small sizes use a larger, brighter galaxy.

Needs Pillow, numpy and scipy, which the project already depends on.
"""

from __future__ import annotations

import argparse
import base64
import io
import re
import sys
import textwrap
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent

CANVAS = 1024                 # every size is reduced from this
CORNER = 0.22                 # corner radius, fraction of the side
SKY = (7, 9, 22)
CORE = (255, 205, 140)
DISK = (190, 140, 190)
ARMS = (85, 150, 255)
NEBULAE = (255, 80, 130)
STARS = (220, 230, 255)

# (where a level ends, blocks across the tile), left to right along the
# transition; -1 is the left edge, 1 the right. Past the last one: the clear image.
LEVELS = ((-0.50, 8), (-0.20, 16), (0.04, 32), (0.22, 64))
TILT = 0.5                    # how far the transition leans along the galaxy
BLOCK_GAIN = 1.45             # averaging dims the thin arms; give it back


def _rgb(colour: tuple) -> np.ndarray:
    return np.array(colour, np.float32) / 255


def _smoothstep(lo: float, hi: float, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


@lru_cache(maxsize=None)
def _galaxy(zoom: float, gain: float) -> np.ndarray:
    """A two-armed spiral filling the canvas, RGB in 0..1. Seeded: same every run."""
    n = CANVAS
    rng = np.random.default_rng(5)
    axis = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(axis, axis)

    def clouds(sigma: float) -> np.ndarray:
        c = gaussian_filter(rng.normal(size=(n, n)).astype(np.float32), sigma)
        return c / c.std()

    tilt = np.radians(-30)
    u = (x * np.cos(tilt) + y * np.sin(tilt)) / zoom
    v = (-x * np.sin(tilt) + y * np.cos(tilt)) / (0.60 * zoom)
    r, theta = np.hypot(u, v), np.arctan2(v, u)
    arm = (0.5 + 0.5 * np.cos(2 * (theta - 2.9 * np.log(r + 0.06)))) ** 2
    fine, coarse = clouds(9), clouds(28)
    disk = np.exp(-r / 0.42) * _smoothstep(1.06, 0.70, r)
    clumps = np.clip(1 + 0.35 * fine + 0.3 * coarse, 0.1, 3)

    light = (np.exp(-r / 0.09) * 5.5)[..., None] * _rgb(CORE)
    light += (disk * 0.7)[..., None] * _rgb(DISK)
    light += (disk * arm * clumps * 4.6 * _smoothstep(0.05, 0.25, r))[..., None] * _rgb(ARMS)
    light += (disk * arm ** 3 * np.clip(fine - 1.1, 0, 3) * 7
              * _smoothstep(0.15, 0.3, r))[..., None] * _rgb(NEBULAE)
    for _ in range(45):
        cx, cy = rng.integers(16, n - 16, 2)
        s2, peak = rng.uniform(1.0, 7.0), rng.uniform(0.5, 2)
        d = np.arange(-16, 17, dtype=np.float32) ** 2
        light[cy - 16:cy + 17, cx - 16:cx + 17] += (
            peak * np.exp(-(d[:, None] + d) / s2))[..., None] * _rgb(STARS)
    glow = np.stack([gaussian_filter(light[..., c], 30) for c in range(3)], -1)
    return 1 - np.exp(-gain * (light + 0.35 * glow) - _rgb(SKY))


@lru_cache(maxsize=None)
def _artwork(small: bool, tilt: float) -> Image.Image:
    """The square picture at full size: blocks on the left, clear on the right."""
    img = _galaxy(*((1.12, 1.5) if small else (0.98, 1.05)))
    out = img.copy()
    # Finest first, so each coarser level covers whole blocks of the one before it.
    for end, across in reversed(LEVELS):
        side = CANVAS // across
        blocks = img.reshape(across, side, across, side, 3).mean((1, 3))
        # Not on the sky: brightening it would show where the blocks end.
        lit = _smoothstep(0.07, 0.25, blocks.max(-1, keepdims=True))
        blocks = 1 - (1 - blocks) ** (1 + (BLOCK_GAIN - 1) * lit)
        centre = (np.arange(across) + 0.5) / across * 2 - 1
        along = centre[None, :] - tilt * centre[:, None]
        full = np.broadcast_to((along < end)[..., None], blocks.shape)
        spread = lambda a, side=side: a.repeat(side, 0).repeat(side, 1)
        out = np.where(spread(full), spread(blocks), out)
    return Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8))


def render_mark(size: int, tilt: float = TILT) -> Image.Image:
    """The icon at ``size`` px."""
    # BOX is exact when block edges fall on pixel edges; LANCZOS would ring there.
    img = _artwork(size <= 48, tilt).resize((size, size), Image.Resampling.BOX)
    mask = Image.new('L', (size * 8, size * 8), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, size * 8 - 1, size * 8 - 1], radius=int(size * 8 * CORNER), fill=255)
    img = img.convert('RGBA')
    img.putalpha(mask.resize((size, size), Image.Resampling.LANCZOS))
    return img


def _font(px: int, weight: int) -> ImageFont.FreeTypeFont:
    """The website's heading font, so the wordmark matches the pages it is on."""
    font = ImageFont.truetype(
        str(ROOT / 'docs' / 'fonts' / 'bricolage-grotesque-normal-latin.woff2'), px)
    font.set_variation_by_axes([96, weight])
    return font


def render_logo(theme: str = 'light', size: tuple = (920, 256)) -> Image.Image:
    """Mark plus wordmark on transparency; ``theme`` names the page it sits on.

    The size is fixed because the website's pages state it.
    """
    if theme == 'dark':
        name_fill, tag_fill = (236, 235, 230, 255), (163, 169, 184, 255)
    else:
        name_fill, tag_fill = (26, 28, 36, 255), (76, 82, 99, 255)
    width, height = size
    img = Image.new('RGBA', size, (0, 0, 0, 0))
    img.alpha_composite(render_mark(height))
    draw = ImageDraw.Draw(img)
    x = int(height * 1.20)
    draw.text((x, height * 0.56), 'OriginStack', font=_font(116, 800),
              fill=name_fill, anchor='ls')
    draw.text((x + 4, height * 0.80), 'astrophotography stacking', font=_font(46, 500),
              fill=tag_fill, anchor='ls')
    if img.getbbox()[2] >= width:
        raise ValueError('the wordmark does not fit the logo')
    return img


def render_tile(width: int, height: int) -> Image.Image:
    """A Microsoft Store tile: the icon at 80% of the height, on transparency."""
    n = round(min(width, height) * 0.8)
    img = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    img.alpha_composite(render_mark(n), ((width - n) // 2, (height - n) // 2))
    return img


def write_siril_icon() -> Path:
    """Put the 64 px mark into the Siril script, which has to be a single file."""
    path = ROOT / 'packaging' / 'siril' / 'OriginStack.py'
    buf = io.BytesIO()
    render_mark(64).save(buf, format='PNG', optimize=True)
    lines = textwrap.wrap(base64.b64encode(buf.getvalue()).decode('ascii'), 96)
    block = 'ICON_PNG = (\n' + ''.join(f'    "{ln}"\n' for ln in lines) + ')\n'
    text, n = re.subn(r'^ICON_PNG = \(\n(?:    "[^"\n]*"\n)*\)\n', lambda _m: block,
                      path.read_text(encoding='utf-8'), flags=re.M)
    if n != 1:
        raise ValueError('the Siril script has no ICON_PNG block')
    path.write_text(text, encoding='utf-8')
    return path


def render_sheet() -> Image.Image:
    sizes = (256, 128, 64, 48, 32, 24, 16)
    row = 296
    img = Image.new('RGBA', (960, 4 * row), (255, 255, 255, 255))
    ImageDraw.Draw(img).rectangle([0, 2 * row, 960, 4 * row], fill=(32, 36, 44, 255))
    for half, theme in enumerate(('light', 'dark')):
        x, y = 20, 2 * half * row + 20
        for n in sizes:
            img.alpha_composite(render_mark(n), (x, y))
            x += n + 20
        img.alpha_composite(render_logo(theme), (20, y + row))
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sheet', type=Path, help='also write a contact sheet here')
    opts = ap.parse_args()

    assets, web = ROOT / 'assets', ROOT / 'docs' / 'img'
    tiles = ROOT / 'packaging' / 'msix' / 'Assets'
    mark, dark = render_mark(512), render_logo('dark')
    out = {
        assets / 'icon.png': mark,
        assets / 'logo.png': render_logo('light'),
        assets / 'logo-dark.png': dark,
        web / 'originstack-logo-512.png': mark,
        web / 'logo-dark.png': dark,
        web / 'favicon.png': render_mark(64),
        tiles / 'StoreLogo.png': render_tile(50, 50),
        tiles / 'Square44x44Logo.png': render_tile(44, 44),
        tiles / 'Square44x44Logo.targetsize-44.png': render_tile(44, 44),
        tiles / 'Square150x150Logo.png': render_tile(150, 150),
        tiles / 'Square310x310Logo.png': render_tile(310, 310),
        tiles / 'Wide310x150Logo.png': render_tile(310, 150),
    }
    for w in (200, 400):
        out[web / f'logo-dark-{w}.webp'] = dark.resize(
            (w, round(w * dark.height / dark.width)), Image.Resampling.LANCZOS)
    for path, img in out.items():
        img.save(path, **({'quality': 92} if path.suffix == '.webp' else {'optimize': True}))

    # Pass every size: the .ico writer would only shrink the largest.
    frames = [render_mark(n) for n in (16, 24, 32, 48, 64, 128, 256)]
    ico = ROOT / 'packaging' / 'icon.ico'
    frames[-1].save(ico, format='ICO', sizes=[f.size for f in frames],
                    append_images=frames[:-1])
    for path in (*out, ico, write_siril_icon()):
        print(f'wrote {path.relative_to(ROOT)}')
    if opts.sheet:
        render_sheet().save(opts.sheet)
        print(f'wrote {opts.sheet}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
