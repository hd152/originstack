"""Draw the website's small illustrations: ``docs/img/art/<name>.svg``.

They hold no words, so the translated pages use the same files, and one script draws them all in one
style. The pages show them with an empty ``alt``: the text beside each picture says the same thing.

    python tools/build_site_art.py            # write all of them
    python tools/build_site_art.py gas start  # only these
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List

OUT = Path(__file__).resolve().parent.parent / 'docs' / 'img' / 'art'
W, H = 480, 240
RED, TEAL, AMBER, PALE, BLUE = '#ff6b57', '#3fc1c6', '#ffb454', '#dbe5f3', '#8fb8ff'
PANEL, EDGE, SCREEN = '#1a2740', '#46597a', '#05080f'
STAR_COLOURS = ('#ffffff', '#ffffff', '#dbe5f3', '#a9c6ff', '#ffd9a0', '#ffb08a')

DEFS = '''<defs>
<linearGradient id="n" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1220"/><stop offset="1" stop-color="#16223a"/></linearGradient>
<radialGradient id="core"><stop offset="0" stop-color="#fff6e0"/><stop offset=".25" stop-color="#ffdca0" stop-opacity=".85"/><stop offset="1" stop-color="#ffb454" stop-opacity="0"/></radialGradient>
<radialGradient id="disc"><stop offset="0" stop-color="#9db8f0" stop-opacity=".55"/><stop offset="1" stop-color="#5f7fc4" stop-opacity="0"/></radialGradient>
<radialGradient id="red"><stop offset="0" stop-color="#ff6b57" stop-opacity=".85"/><stop offset="1" stop-color="#b3312a" stop-opacity="0"/></radialGradient>
<radialGradient id="teal"><stop offset="0" stop-color="#3fc1c6" stop-opacity=".8"/><stop offset="1" stop-color="#1d7f86" stop-opacity="0"/></radialGradient>
<radialGradient id="glow"><stop offset=".3" stop-color="#ffffff"/><stop offset=".42" stop-color="#cfdcf5" stop-opacity=".7"/><stop offset="1" stop-color="#8fa6d0" stop-opacity="0"/></radialGradient>
<linearGradient id="haze" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="#c98a5a" stop-opacity=".75"/><stop offset="1" stop-color="#c98a5a" stop-opacity="0"/></linearGradient>
<linearGradient id="rainbow"><stop offset="0" stop-color="#6a3df0"/><stop offset=".2" stop-color="#2f6bff"/><stop offset=".4" stop-color="#1fc46a"/><stop offset=".6" stop-color="#f2e13a"/><stop offset=".75" stop-color="#ff8a2a"/><stop offset="1" stop-color="#c01818"/></linearGradient>
</defs>'''


def rect(x, y, w, h, fill=PANEL, stroke=EDGE, r=6, extra=''):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2" {extra}/>'


def dot(x, y, r, fill='#fff', extra=''):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" {extra}/>'


def line(points, stroke=PALE, width=3, extra=''):
    d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in points)
    return (f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round" {extra}/>')


def stars(x, y, w, h, n, seed, r=(.7, 2.2), colours=STAR_COLOURS):
    rng = random.Random(seed)
    return ''.join(dot(x + rng.uniform(4, w - 4), y + rng.uniform(4, h - 4), rng.uniform(*r) * rng.uniform(.6, 1),
                       rng.choice(colours)) for _ in range(n))


def noise(x, y, w, h, n, seed):
    rng = random.Random(seed)
    cols = ('#7d8aa0', '#a05a5a', '#5a8f6a', '#5a6aa8')
    return ''.join(f'<rect x="{x + rng.uniform(3, w - 6):.0f}" y="{y + rng.uniform(3, h - 6):.0f}" width="3" height="3" '
                   f'fill="{rng.choice(cols)}" opacity="{rng.uniform(.4, .9):.1f}"/>' for _ in range(n))


def galaxy(cx, cy, r, tilt=-25):
    arms = ''
    for start in (0, math.pi):
        pts = []
        for i in range(34):
            a = i * .17
            q = r * (.1 + .9 * i / 33)
            pts.append((q * math.cos(a + start), q * math.sin(a + start)))
        arms += line(pts, '#b9ccff', r * .15, 'opacity=".45"') + line(pts, '#ffffff', r * .045, 'opacity=".55"')
    return (f'<g transform="translate({cx} {cy}) rotate({tilt}) scale(1 .58)">{dot(0, 0, r * 1.15, "url(#disc)")}{arms}'
            f'{dot(0, 0, r * .42, "url(#core)")}</g>')


def nebula(cx, cy, r, gas=True):
    if not gas:
        return dot(cx, cy, r * .8, 'url(#red)', 'opacity=".22"')
    return (dot(cx - r * .35, cy - r * .1, r * .85, 'url(#red)') + dot(cx + r * .4, cy + r * .15, r * .75, 'url(#red)')
            + dot(cx + r * .05, cy, r * .6, 'url(#teal)'))


def picture(x, y, w, h, inside, border='#dbe5f3', bw=3):
    """A framed picture; ``inside`` is drawn clipped to it."""
    cid = f'c{x}-{y}-{w}'.replace('.', '')
    return (f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{SCREEN}"/><g clip-path="url(#{cid})">{inside}</g>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{border}" stroke-width="{bw}"/>')


def arrow(x, y, length=44, colour=TEAL):
    return line([(x, y), (x + length, y)], colour, 5) + line([(x + length - 12, y - 11), (x + length, y), (x + length - 12, y + 11)],
                                                            colour, 5)


def tick(cx, cy, r=16, colour=TEAL):
    return dot(cx, cy, r, colour) + line([(cx - r * .45, cy + r * .02), (cx - r * .1, cy + r * .38), (cx + r * .5, cy - r * .35)],
                                         '#fff', r * .24)


def play(cx, cy, r):
    return dot(cx, cy, r, RED) + f'<path d="M{cx - r * .3} {cy - r * .45} L{cx + r * .5} {cy} L{cx - r * .3} {cy + r * .45} z" fill="#fff"/>'


def folder(x, y, w, h):
    return (f'<path d="M{x} {y + h} V{y + 8} q0 -8 8 -8 H{x + w * .36} l12 16 H{x + w - 8} q8 0 8 8 V{y + h} z" fill="#c98f3c"/>'
            f'<path d="M{x} {y + h} V{y + 34} H{x + w} V{y + h} q0 0 -6 0 H{x + 6} z" fill="{AMBER}"/>')


def window(x, y, w, h, inside=''):
    return (rect(x, y, w, h, '#0f182b', EDGE, 8) + f'<path d="M{x + 1} {y + 24} H{x + w - 1}" stroke="{EDGE}" stroke-width="2"/>'
            + ''.join(dot(x + 14 + 13 * i, y + 12, 3.6, c) for i, c in enumerate((RED, AMBER, TEAL))) + inside)


def bars(x, y, widths, colour=EDGE, gap=14, h=6):
    return ''.join(f'<rect x="{x}" y="{y + i * gap}" width="{w}" height="{h}" rx="3" fill="{colour}"/>' for i, w in enumerate(widths))


def tripod(cx, y, h=64, spread=38):
    return ''.join(line([(cx, y), (cx + d, y + h)], '#8a9ab4', 6) for d in (-spread, 0, spread))


def paper(x, y, w, h, inside=''):
    return rect(x, y, w, h, '#eef2f6', '#b9c5d4', 3) + inside


def frames(x, y, n, inside: Callable[[int, int, int], str], w=120, h=84, step=16):
    return ''.join(picture(x + i * step, y + i * step, w, h, inside(x + i * step, y + i * step, i), '#8a9ab4', 2) for i in range(n))


def split(left, right):
    """One picture, before on the left and after on the right."""
    return (f'<clipPath id="l"><rect width="240" height="240"/></clipPath><clipPath id="r"><rect x="240" width="240" height="240"/></clipPath>'
            f'<rect width="480" height="240" fill="{SCREEN}"/><g clip-path="url(#l)">{left}</g><g clip-path="url(#r)">{right}</g>'
            f'<path d="M240 0 V240" stroke="#fff" stroke-width="3"/>' + dot(240, 120, 15)
            + line([(235, 113), (229, 120), (235, 127)], '#14213a', 3) + line([(245, 113), (251, 120), (245, 127)], '#14213a', 3))


def glow_star(x, y, r, colour):
    return dot(x, y, r * 2.2, colour, 'opacity=".22"') + dot(x, y, r, colour)


def corona(cx, cy, r, seed=4):
    rng, rays = random.Random(seed), ''
    for i in range(46):
        a = i * 2 * math.pi / 46 + rng.uniform(-.05, .05)
        q = r * rng.uniform(1.5, 2.5) * (1 + .3 * abs(math.cos(a)))
        rays += line([(cx + r * math.cos(a), cy + r * math.sin(a)), (cx + q * math.cos(a), cy + q * math.sin(a))], '#dfe8fb', 3, 'opacity=".3"')
    return dot(cx, cy, r * 2.4, 'url(#glow)') + rays + dot(cx, cy, r, '#04060b')


# ── the pictures ──
def _frame_noisy(x, y, i):
    return noise(x, y, 120, 84, 46, 30 + i) + stars(x, y, 120, 84, 9, 7)


def telescope_origin():
    return (tripod(240, 158) + rect(216, 128, 48, 34, '#33435f') + '<path d="M196 142 V84 q0 -14 14 -14" fill="none" stroke="#8a9ab4" stroke-width="16"/>'
            '<g transform="rotate(-32 250 84)">' + rect(196, 48, 116, 74, '#e4e9f0', '#aab7c9', 10) + rect(304, 42, 16, 86, '#33435f', '#8a9ab4', 4)
            + dot(330, 85, 12, '#33435f') + '<path d="M196 100 H304" stroke="#ff8a3c" stroke-width="7"/></g>')


def telescope_seestar():
    return (tripod(240, 172, 52, 32) + rect(196, 146, 88, 30, '#d5dce6', '#aab7c9', 10)
            + rect(188, 62, 26, 96, '#eef2f6', '#aab7c9', 12) + rect(266, 62, 26, 96, '#eef2f6', '#aab7c9', 12)
            + '<g transform="rotate(-24 240 90)">' + rect(212, 34, 56, 108, '#eef2f6', '#aab7c9', 14) + dot(240, 58, 17, '#0b1220')
            + dot(240, 58, 11, '#2b4a86') + dot(236, 54, 3, '#dbe5f3') + '</g>')


def telescope_dwarf():
    return (tripod(240, 164, 58, 34) + rect(168, 132, 144, 34, '#39465c', '#8a9ab4', 10)
            + '<g transform="rotate(-10 240 96)">' + rect(178, 60, 124, 72, '#5a6880', '#aab7c9', 12) + dot(216, 96, 23, '#0b1220')
            + dot(216, 96, 15, '#2b4a86') + dot(210, 90, 4, '#dbe5f3') + dot(272, 96, 12, '#0b1220') + dot(272, 96, 7, '#2b4a86') + '</g>')


def dslr():
    return (rect(150, 78, 180, 112, '#2a3548', '#8a9ab4', 14) + '<path d="M206 80 l14 -26 h42 l14 26 z" fill="#2a3548" stroke="#8a9ab4" stroke-width="2"/>'
            + rect(150, 78, 34, 112, '#39465c', '#8a9ab4', 14) + dot(241, 136, 46, '#0b1220', 'stroke="#aab7c9" stroke-width="5"')
            + dot(241, 136, 30, '#1d3563') + dot(241, 136, 16, '#0b1220') + dot(229, 123, 6, '#dbe5f3') + dot(310, 98, 6, RED))


def astro_camera():
    return ('<g transform="rotate(-18 240 124)">' + rect(96, 92, 136, 64, '#e4e9f0', '#aab7c9', 4) + rect(82, 84, 20, 80, '#33435f', '#8a9ab4', 4)
            + rect(232, 104, 36, 40, '#33435f', '#8a9ab4', 3) + rect(268, 82, 92, 84, RED, '#ffb3a7', 12)
            + ''.join(f'<path d="M{x} 92 V156" stroke="#b3312a" stroke-width="5"/>' for x in (300, 316, 332)) + '</g>'
            + line([(354, 96), (392, 110), (402, 168), (440, 196)], '#8a9ab4', 5))


def folder_art():
    return (frames(150, 26, 3, _frame_noisy) + folder(140, 104, 200, 110) + dot(322, 196, 20, TEAL)
            + line([(322, 186), (322, 206)], '#fff', 4) + line([(312, 196), (332, 196)], '#fff', 4))


def start():
    return (frames(28, 54, 4, _frame_noisy, 100, 72, 14) + arrow(178, 120, 40) + play(266, 120, 32) + arrow(312, 120, 34)
            + picture(362, 78, 100, 84, stars(362, 78, 100, 84, 9, 7) + galaxy(412, 120, 30)))


def finished():
    return picture(110, 28, 260, 184, stars(110, 28, 260, 184, 46, 11) + galaxy(240, 120, 78), '#fff', 7)


def star_colour():
    items = ((70, '#9dbdff', 17), (150, '#dbe6ff', 13), (232, '#ffffff', 19), (318, '#ffd48a', 15), (404, '#ff9a6a', 18))
    return (stars(0, 0, W, 170, 26, 5, (.6, 1.4)) + ''.join(glow_star(x, 96, r, c) for x, c, r in items)
            + '<rect x="48" y="174" width="384" height="14" rx="7" fill="url(#sc)"/><linearGradient id="sc"><stop offset="0" stop-color="#7fa8ff"/>'
              '<stop offset=".5" stop-color="#fff"/><stop offset="1" stop-color="#ff8350"/></linearGradient>'
            + ''.join(line([(x, 128), (x, 168)], EDGE, 2, 'stroke-dasharray="3 6"') for x, _, _ in items))


def gradient():
    base = stars(0, 0, W, H, 60, 8) + galaxy(240, 118, 74)
    return split(base + '<rect width="480" height="240" fill="url(#haze)"/>', base)


def clean_sky():
    base = stars(0, 0, W, H, 40, 9) + nebula(250, 120, 82)
    return split('<rect width="480" height="240" fill="#1d3a2c"/>' + base + noise(0, 0, 240, 240, 130, 2), base)


def denoise():
    base = stars(0, 0, W, H, 40, 15) + galaxy(240, 120, 90)
    return split(base + noise(0, 0, 240, 240, 330, 3), base)


def tighten():
    big = stars(0, 0, W, H, 70, 16, (3, 7))
    return split(galaxy(240, 120, 84) + big, stars(0, 0, W, H, 70, 16, (.8, 2)) + galaxy(240, 120, 84))


def _histogram(x, y, w, h):
    pts = [(x, y + h)] + [(x + w * i / 40, y + h - h * .9 * math.exp(-((i - 7) / (3 if i < 7 else 8)) ** 2)) for i in range(41)] + [(x + w, y + h)]
    return '<path d="M' + ' L'.join(f'{a:.0f} {b:.0f}' for a, b in pts) + ' z" fill="#33435f"/>'


def _curve(x, y, w, h):
    pts = [(x + w * t / 24, y + h - h * (t / 24 + .16 * math.sin(2 * math.pi * (t / 24 - .5)))) for t in range(25)]
    return (rect(x, y, w, h, SCREEN, EDGE, 4) + _histogram(x + 2, y, w - 4, h) + line([(x, y + h), (x + w, y)], EDGE, 2, 'stroke-dasharray="5 7"')
            + line(pts, AMBER, 5) + dot(*pts[6], 8, SCREEN, f'stroke="{AMBER}" stroke-width="4"') + dot(*pts[18], 8, SCREEN, f'stroke="{AMBER}" stroke-width="4"'))


def curve():
    sliders = ''.join(line([(280, y), (430, y)], EDGE, 6) + line([(280, y), (280 + v, y)], c, 6) + dot(280 + v, y, 10, '#fff')
                      for y, v, c in ((58, 96, RED), (100, 60, AMBER), (142, 118, TEAL), (184, 78, BLUE)))
    return _curve(54, 34, 176, 172) + sliders


def stretch():
    dark = stars(20, 60, 130, 120, 7, 3)
    return (picture(20, 66, 130, 108, dark) + _curve(180, 62, 116, 116)
            + picture(330, 66, 130, 108, stars(330, 66, 130, 108, 20, 3) + galaxy(395, 120, 42)))


def install():
    return (rect(120, 36, 240, 146, '#0f182b', '#8a9ab4', 10) + '<path d="M92 196 H388 l-20 16 H112 z" fill="#8a9ab4"/>'
            + line([(240, 62), (240, 124)], TEAL, 10) + line([(214, 100), (240, 126), (266, 100)], TEAL, 10) + line([(196, 152), (284, 152)], PALE, 8))


def browser():
    return (window(84, 24, 312, 192) + rect(136, 29, 244, 14, PANEL, EDGE, 7)
            + picture(102, 62, 170, 138, stars(102, 62, 170, 138, 26, 21) + galaxy(187, 131, 52), EDGE, 2)
            + ''.join(tick(302, y, 9) + bars(320, y - 3, (58,)) for y in (76, 104, 132, 160)) + rect(292, 180, 86, 18, TEAL, TEAL, 4))


def app():
    return (window(60, 20, 360, 200) + bars(76, 58, (110,), PANEL, 14, 12)
            + ''.join(rect(76 + 42 * (i % 3), 82 + 36 * (i // 3), 36, 30, SCREEN, RED if i == 1 else EDGE, 4) + dot(94 + 42 * (i % 3), 97 + 36 * (i // 3), 5, c)
                      for i, c in enumerate((PALE, AMBER, RED, BLUE, PALE, TEAL)))
            + rect(76, 184, 60, 20, RED, RED, 5) + bars(148, 191, (48,), PANEL)
            + picture(216, 44, 190, 160, stars(216, 44, 190, 160, 32, 23) + galaxy(311, 124, 60), EDGE, 2))


def siril():
    return (window(34, 36, 220, 150, picture(48, 74, 192, 98, stars(48, 74, 192, 98, 24, 31) + nebula(144, 122, 44), EDGE, 2))
            + window(226, 66, 220, 150, ''.join(line([(244, y), (244 + w, y)], c, 6) for y, w, c in
                                               ((112, 90, TEAL), (132, 150, EDGE), (152, 120, EDGE), (172, 170, AMBER), (192, 70, EDGE)))))


def _targets(x, y, w, h, kind):
    cx, cy = x + w / 2, y + h / 2
    inside = {'galaxy': galaxy(cx, cy, h * .4), 'nebula': nebula(cx, cy, h * .5),
              'cluster': stars(cx - h * .3, cy - h * .3, h * .6, h * .6, 46, 41, (.8, 2)),
              'comet': f'<path d="M{cx - 6} {cy + 14} L{cx + 34} {cy - 46} L{cx + 8} {cy + 20} z" fill="{TEAL}" opacity=".4"/>' + glow_star(cx, cy + 16, 7, '#d9fff4'),
              'ring': dot(cx, cy, h * .22, 'none', f'stroke="{TEAL}" stroke-width="9" opacity=".8"') + dot(cx, cy, h * .29, 'none', f'stroke="{RED}" stroke-width="4" opacity=".8"'),
              'field': stars(x, y, w, h, 50, 42)}[kind]
    return stars(x, y, w, h, 14, hash_name(kind)) + inside


def hash_name(name):
    return sum(ord(c) * (i + 1) for i, c in enumerate(name))


def gallery():
    kinds = ('galaxy', 'nebula', 'cluster', 'comet', 'ring', 'field')
    return ''.join(picture(42 + 136 * (i % 3), 24 + 100 * (i // 3), 124, 90, _targets(42 + 136 * (i % 3), 24 + 100 * (i // 3), 124, 90, k), PALE, 3)
                   for i, k in enumerate(kinds))


def samples():
    return folder(70, 62, 170, 128) + ''.join(
        picture(x, y, 96, 66, _targets(x, y, 96, 66, k), PALE, 3) for x, y, k in ((270, 28, 'galaxy'), (346, 88, 'nebula'), (270, 148, 'comet')))


def sample():
    return folder(66, 60, 190, 132) + arrow(272, 128, 34) + picture(322, 74, 128, 104, stars(322, 74, 128, 104, 16, 51) + galaxy(386, 126, 42))


def finish():
    return (picture(26, 34, 218, 172, stars(26, 34, 218, 172, 30, 61) + galaxy(135, 120, 70)) + _curve(274, 34, 84, 84)
            + ''.join(dot(388 + 28 * (i % 3), 50 + 34 * (i // 3), 10, c) for i, c in enumerate((RED, AMBER, '#53c46a', TEAL, BLUE, '#d56bd0')))
            + ''.join(line([(276, y), (446, y)], EDGE, 6) + line([(276, y), (276 + v, y)], RED, 6) + dot(276 + v, y, 9, '#fff')
                      for y, v in ((144, 60), (170, 108), (196, 84))))


def check():
    body = picture(46, 30, 230, 180, stars(46, 30, 230, 180, 34, 71) + nebula(160, 120, 74))
    marks = dot(92, 66, 17, 'none', f'stroke="{AMBER}" stroke-width="4"') + dot(226, 170, 19, 'none', f'stroke="{AMBER}" stroke-width="4"')
    return (body + marks + ''.join(dot(320, y, 14, c) + bars(346, y - 9, (96, w), EDGE, 13, 6) for y, c, w in
                                   ((66, AMBER, 60), (120, AMBER, 74), (174, TEAL, 44))) + line([(314, 174), (318, 179), (327, 168)], '#fff', 3))


def fix():
    return (picture(30, 58, 160, 124, stars(30, 58, 160, 124, 6, 81) + galaxy(110, 120, 34)) + arrow(212, 120, 50)
            + picture(290, 58, 160, 124, '<rect x="290" y="58" width="160" height="124" fill="#111a2b"/>' + stars(290, 58, 160, 124, 30, 81)
                      + galaxy(370, 120, 60)) + tick(446, 60, 18))


def gas_plain():
    return picture(90, 26, 300, 188, nebula(240, 120, 84, False) + stars(90, 26, 300, 188, 60, 91, (1, 3.2)), '#8a9ab4')


def gas_filtered():
    return (picture(130, 26, 300, 188, nebula(280, 120, 92) + stars(130, 26, 300, 188, 60, 91, (.7, 2), ('#e8c9c4', '#cfe3e2')), '#8a9ab4')
            + dot(74, 120, 44, '#241a3a', 'stroke="#aab7c9" stroke-width="8"') + '<path d="M52 142 L96 98" stroke="#ff6b57" stroke-width="7" opacity=".8"/>'
              '<path d="M44 122 L76 90" stroke="#3fc1c6" stroke-width="7" opacity=".8"/>')


def gas_both():
    return picture(90, 26, 300, 188, nebula(240, 120, 92) + stars(90, 26, 300, 188, 60, 91, (1, 3)), '#fff', 6)


def gas():
    return (picture(22, 20, 150, 92, nebula(97, 66, 42, False) + stars(22, 20, 150, 92, 24, 92, (1, 2.8)), '#8a9ab4', 2)
            + picture(22, 128, 150, 92, nebula(97, 174, 48) + stars(22, 128, 150, 92, 24, 92, (.6, 1.6), ('#e8c9c4',)), '#8a9ab4', 2)
            + line([(188, 66), (214, 100)], TEAL, 5) + line([(188, 174), (214, 140)], TEAL, 5) + dot(224, 120, 15, TEAL) + line([(224, 112), (224, 128)], '#fff', 4)
            + line([(216, 120), (232, 120)], '#fff', 4) + picture(256, 42, 204, 156, nebula(358, 120, 72) + stars(256, 42, 204, 156, 34, 92, (1, 2.8)), '#fff', 4))


def trail():
    pts = [(92 + 34 * i, 176 - 15 * i) for i in range(9)]
    return (stars(0, 0, W, H, 60, 101) + line([pts[0], pts[-1]], AMBER, 2, 'stroke-dasharray="4 8" opacity=".7"')
            + ''.join(dot(x, y, 4 + (i == 8) * 2, AMBER, f'opacity="{.35 + .08 * i:.2f}"') for i, (x, y) in enumerate(pts))
            + dot(*pts[-1], 20, 'none', f'stroke="{RED}" stroke-width="4"'))


def file_check():
    return (paper(150, 22, 150, 196, bars(170, 48, (110, 90, 104, 84, 110, 96, 60), '#9aa9bd', 22, 7))
            + dot(320, 150, 40, 'none', 'stroke="#dbe5f3" stroke-width="9"') + line([(348, 180), (380, 214)], PALE, 13) + tick(320, 150, 22))


def send():
    return (paper(92, 62, 104, 132, bars(108, 84, (72, 56, 68, 50), '#9aa9bd', 22, 7)) + arrow(218, 128, 56)
            + dot(364, 122, 62, '#1d3563', f'stroke="{BLUE}" stroke-width="3"')
            + f'<g fill="none" stroke="{BLUE}" stroke-width="2.5"><ellipse cx="364" cy="122" rx="26" ry="62"/><path d="M302 122 H426 M312 90 H416 M312 154 H416"/></g>')


def grating():
    rules = ''.join(f'<path d="M{x} 66 V174" stroke="#aab7c9" stroke-width="2"/>' for x in range(196, 246, 7))
    fan = ''.join(f'<path d="M248 120 L436 {y} L436 {y + 15} z" fill="{c}" opacity=".85"/>'
                  for y, c in zip(range(134, 224, 15), ('#6a3df0', '#2f6bff', '#1fc46a', '#f2e13a', '#ff8a2a', '#c01818')))
    return (glow_star(56, 120, 14, '#fff') + line([(80, 120), (190, 120)], '#fff', 5) + rect(188, 58, 62, 124, '#1d3563', PALE, 4, 'opacity=".9"') + rules
            + line([(250, 120), (436, 96)], '#fff', 4, 'opacity=".6"') + fan)


def streak():
    return (picture(60, 24, 360, 192, stars(60, 24, 360, 192, 34, 111) + '<g transform="rotate(-8 240 120)">' + glow_star(104, 120, 11, '#fff')
            + '<rect x="188" y="111" width="196" height="18" rx="4" fill="url(#rainbow)"/>'
            + ''.join(f'<rect x="{x}" y="111" width="4" height="18" fill="#05080f" opacity=".75"/>' for x in (206, 226, 262, 340)) + '</g>'))


def chart():
    lines, pts = (100, 142, 214, 346), []
    for i in range(121):
        x = 60 + 3 * i
        y = 196 - 74 * math.sin(math.pi * min(1, (i + 12) / 134)) ** .6
        pts.append((x, y + sum(40 * math.exp(-((x - c) / 6) ** 2) for c in lines)))
    return ('<rect x="60" y="30" width="360" height="44" rx="3" fill="url(#rainbow)"/>'
            + ''.join(f'<rect x="{x - 2}" y="30" width="5" height="44" fill="#05080f" opacity=".75"/>' + line([(x, 82), (x, 116)], EDGE, 2, 'stroke-dasharray="3 5"') for x in lines)
            + line(pts, BLUE, 4) + line([(60, 90), (60, 212), (424, 212)], '#8a9ab4', 3))


def spectrum():
    return (glow_star(66, 72, 13, '#fff') + '<path d="M116 40 l34 64 h-68 z" fill="#1d3563" stroke="#dbe5f3" stroke-width="3" transform="translate(24 0)"/>'
            '<rect x="196" y="52" width="250" height="42" rx="3" fill="url(#rainbow)"/>'
            + ''.join(f'<rect x="{x}" y="52" width="4" height="42" fill="#05080f" opacity=".75"/>' for x in (226, 252, 304, 396))
            + line([(82, 72), (120, 72)], '#fff', 4)
            + line([(196 + 2.5 * i, 176 - 38 * math.sin(math.pi * (i + 8) / 116) ** .7 + sum(40 * math.exp(-((196 + 2.5 * i - c) / 5) ** 2) for c in (228, 254, 306, 398)))
                    for i in range(101)], BLUE, 4) + line([(190, 118), (190, 204), (448, 204)], '#8a9ab4', 3))


def exposures():
    out = ''
    for i, k in enumerate((.72, 1.05, 1.5)):
        x = 26 + 146 * i
        cx, cy = x + 68, 100
        out += (picture(x, 40, 136, 120, f'<g transform="translate({cx} {cy}) scale({k}) translate({-cx} {-cy})">{corona(cx, cy, 24)}</g>' + dot(cx, cy, 24, '#04060b'), '#8a9ab4', 2)
                + dot(cx, 190, 17, 'none', 'stroke="#dbe5f3" stroke-width="4"')
                + f'<path d="M{cx} 190 V178 A12 12 0 {int(i == 2)} 1 {(cx + 9, cx, cx - 11)[i]} {(182, 202, 186)[i]} z" fill="{AMBER}"/>')
    return out


def eclipse():
    return stars(0, 0, W, H, 18, 121, (.6, 1.3)) + corona(240, 120, 44)


def pipeline():
    small = ''.join(picture(24 + 8 * i, 78 + 8 * i, 74, 56, noise(24 + 8 * i, 78 + 8 * i, 74, 56, 18, i), '#8a9ab4', 2) for i in range(4))
    gears = ''.join(rect(x, 86, 64, 68, c, c, 6) for x, c in ((160, '#1d7f86'), (236, '#4fa3a8'), (312, RED)))
    return (small + arrow(132, 120, 20, PALE) + gears + arrow(384, 120, 14, PALE) + line([(178, 120), (190, 132), (208, 106)], '#fff', 5)
            + stars(236, 86, 64, 68, 9, 5, (1.4, 3)) + _histogram(320, 96, 48, 48).replace('#33435f', '#fff') + picture(406, 84, 62, 72, galaxy(437, 120, 24)))


def seeing():
    def bell(cx, s, a, c):
        return line([(cx + 4 * i, 196 - a * math.exp(-((4 * i / s) ** 2) / 2)) for i in range(-24, 25)], c, 5)
    return glow_star(136, 62, 22, PALE) + glow_star(344, 62, 9, '#fff') + arrow(216, 62) + bell(136, 34, 64, '#8a9ab4') + bell(344, 13, 92, TEAL) + line([(30, 200), (450, 200)], EDGE, 3)


def gears_of_nights():
    return ''.join(f'<g transform="rotate({a} 240 120)">' + rect(140, 52, 200, 136, 'none', c, 2, 'opacity=".9"') + '</g>' for a, c in ((-24, EDGE), (-8, '#8a9ab4'), (8, TEAL), (24, BLUE))) + stars(150, 40, 180, 160, 26, 131) + galaxy(240, 120, 52)


def paper_one():
    return (paper(160, 18, 160, 204, bars(180, 38, (120, 84), '#14213a', 14, 8) + bars(180, 78, (120, 112, 120, 96), '#9aa9bd', 12, 5)
                  + line([(182, 200), (208, 178), (234, 186), (262, 152), (298, 142)], '#b3312a', 4) + line([(180, 136), (180, 204), (300, 204)], '#56667c', 3)))


def papers():
    return ''.join(f'<g transform="rotate({a} 240 230)">' + paper(180, 36, 120, 164, bars(196, 54, (88, 60), '#14213a', 13, 7) + bars(196, 92, (88, 80, 88, 66, 88, 74), '#9aa9bd', 14, 5)) + '</g>'
                   for a in (-26, -9, 9, 26))


def compare():
    return ''.join(picture(x, 42, 124, 120, stars(x, 42, 124, 120, 18, 171) + galaxy(x + 62, 102, 46), PALE, 3) + bars(x + 12, 180, (100, 72), EDGE)
                   for x in (42, 178, 314))


def terminal():
    return window(76, 26, 328, 188, line([(98, 72), (110, 82), (98, 92)], TEAL, 5) + bars(124, 78, (150,), PALE, 0, 8)
                  + bars(98, 112, (240, 196, 262), EDGE, 22, 8) + line([(98, 178), (110, 188), (98, 198)], TEAL, 5) + '<rect x="124" y="178" width="12" height="20" fill="#dbe5f3"/>')


def new():
    rays = ''.join(line([(240 + 62 * math.cos(a), 120 + 62 * math.sin(a)), (240 + 88 * math.cos(a), 120 + 88 * math.sin(a))], AMBER, 6)
                   for a in (i * math.pi / 6 for i in range(12)))
    pts = ' '.join(f'{240 + r * math.sin(i * math.pi / 5):.0f},{120 - r * math.cos(i * math.pi / 5):.0f}' for i in range(10) for r in ((48, 21)[i % 2],))
    return stars(0, 0, W, H, 26, 141, (.6, 1.4)) + rays + f'<polygon points="{pts}" fill="{AMBER}"/>'


def versus():
    base = nebula(240, 120, 104)
    return split(base + stars(0, 0, W, H, 44, 151, (1.6, 4)), base + stars(0, 0, W, H, 44, 151, (1, 2.8)))


def share():
    return (picture(96, 20, 230, 168, stars(96, 20, 230, 168, 32, 161) + nebula(211, 104, 72), '#fff', 5) + rect(94, 188, 234, 34, '#fff', '#fff', 0)
            + bars(106, 198, (92, 150), '#56667c', 11, 5) + line([(362, 120), (416, 82)], TEAL, 5) + line([(362, 120), (416, 158)], TEAL, 5)
            + dot(362, 120, 13, TEAL) + dot(418, 80, 13, TEAL) + dot(418, 160, 13, TEAL))


def _down(cx, cy, r):
    return dot(cx, cy, r, TEAL) + line([(cx, cy - r * .5), (cx, cy + r * .4)], '#fff', r * .2) + line(
        [(cx - r * .38, cy + r * .05), (cx, cy + r * .45), (cx + r * .38, cy + r * .05)], '#fff', r * .2)


def _little_app(x, y, w, h):
    return picture(x, y, w, h, stars(x, y, w, h, 16, 181) + galaxy(x + w / 2, y + h / 2, h * .36), EDGE, 2)


def install_windows():
    """A desktop monitor: window buttons on the right, a task bar with its icons in the middle."""
    buttons = (line([(302, 58), (310, 58)], PALE, 2) + f'<rect x="318" y="54" width="8" height="8" fill="none" stroke="{PALE}" stroke-width="2"/>'
               + line([(334, 54), (342, 62)], PALE, 2) + line([(342, 54), (334, 62)], PALE, 2))
    return (rect(98, 22, 284, 166, '#1d3563', '#8a9ab4', 8) + rect(222, 188, 36, 20, '#8a9ab4', '#8a9ab4', 0) + rect(182, 206, 116, 10, '#8a9ab4', '#8a9ab4', 4)
            + rect(128, 44, 224, 108, '#0f182b', EDGE, 4) + buttons + _little_app(140, 72, 200, 70)
            + '<rect x="100" y="164" width="280" height="22" fill="#0b1220"/>'
            + ''.join(f'<rect x="{x}" y="169" width="12" height="12" rx="2" fill="{c}"/>' for x, c in ((194, BLUE), (214, PALE), (234, AMBER), (254, RED), (274, TEAL)))
            + _down(372, 180, 26))


def install_mac():
    """A laptop: menu bar on top, round window buttons on the left, a dock below."""
    return (rect(108, 22, 264, 168, '#2a3f6e', '#aab7c9', 10) + '<path d="M78 194 H402 l-14 16 H92 z" fill="#aab7c9"/>'
            + '<rect x="110" y="24" width="260" height="12" fill="#dbe5f3" opacity=".85"/>' + window(142, 46, 196, 104, _little_app(154, 78, 172, 62))
            + '<rect x="172" y="160" width="136" height="24" rx="8" fill="#dbe5f3" opacity=".35"/>'
            + ''.join(f'<rect x="{x}" y="164" width="16" height="16" rx="5" fill="{c}"/>' for x, c in ((180, BLUE), (202, TEAL), (224, RED), (246, AMBER), (268, PALE)))
            + _down(372, 180, 26))


def install_linux():
    """A terminal beside the app it installs."""
    return (window(44, 34, 214, 156, line([(62, 76), (72, 85), (62, 94)], TEAL, 4) + bars(84, 82, (128,), PALE)
                   + line([(62, 104), (72, 113), (62, 122)], TEAL, 4) + bars(84, 110, (96,), PALE)
                   + line([(62, 132), (72, 141), (62, 150)], TEAL, 4) + bars(84, 138, (70,), PALE) + '<rect x="162" y="133" width="9" height="16" fill="#dbe5f3"/>')
            + window(222, 74, 214, 134, _little_app(234, 108, 190, 88)) + _down(436, 60, 26))


def reads():
    """Frames of several kinds going into one picture."""
    def file(x, y, colour):
        return (f'<path d="M{x} {y} h44 l18 18 v58 h-62 z" fill="#eef2f6" stroke="#b9c5d4" stroke-width="2"/><path d="M{x + 44} {y} v18 h18 z" fill="#b9c5d4"/>'
                f'<rect x="{x}" y="{y + 48}" width="62" height="18" fill="{colour}"/>' + dot(x + 22, y + 26, 5, '#56667c') + dot(x + 38, y + 36, 3, '#56667c'))
    return (''.join(file(x, y, c) for x, y, c in ((34, 30, RED), (112, 30, TEAL), (34, 130, AMBER), (112, 130, BLUE)))
            + arrow(200, 120, 48) + picture(276, 54, 172, 132, stars(276, 54, 172, 132, 26, 191) + galaxy(362, 120, 54), '#fff', 5))


def no_cloud():
    """The work stays on the computer: a laptop with a tick, a cloud crossed out."""
    return (rect(48, 62, 206, 124, '#0f182b', '#8a9ab4', 8) + '<path d="M24 190 H278 l-14 14 H38 z" fill="#8a9ab4"/>' + _little_app(62, 76, 178, 96) + tick(250, 66, 20)
            + '<path d="M340 152 a30 30 0 0 1 2 -60 a42 42 0 0 1 78 -8 a34 34 0 0 1 8 68 z" fill="#33435f" stroke="#8a9ab4" stroke-width="3"/>'
            + line([(326, 172), (440, 60)], RED, 8))


def every_frame():
    return (frames(188, 22, 5, _frame_noisy, 170, 116, 18) + '<g transform="translate(-138 34) scale(.95)">' + telescope_seestar() + '</g>')


def cards():
    return ''.join(picture(42 + 136 * i, 60, 124, 120, _targets(42 + 136 * i, 60, 124, 120, k), RED if i == 1 else '#8a9ab4', 6 if i == 1 else 2)
                   for i, k in enumerate(('galaxy', 'nebula', 'cluster'))) + tick(296, 62, 17, RED)


def light_curve():
    """A star's brightness frame by frame, with a dip."""
    rng = random.Random(7)
    pts = []
    for i in range(27):
        x = 74 + 13 * i
        dip = 74 / (1 + math.exp(-(x - 200) / 9)) / (1 + math.exp((x - 304) / 9))
        pts.append((x, 78 + dip + rng.uniform(-6, 6)))
    curve_line = [(74 + 2 * i, 78 + 74 / (1 + math.exp(-(74 + 2 * i - 200) / 9)) / (1 + math.exp((74 + 2 * i - 304) / 9))) for i in range(170)]
    return (line(curve_line, TEAL, 3, 'opacity=".55"')
            + ''.join(line([(x, y - 11), (x, y + 11)], EDGE, 2) + dot(x, y, 4.5, AMBER) for x, y in pts)
            + line([(52, 30), (52, 206), (432, 206)], '#8a9ab4', 3))


def double_star():
    """Two stars close together, with the line and the angle between them."""
    a, b = (196, 138), (300, 86)
    return (stars(0, 0, W, H, 44, 33, (.6, 1.5)) + line([a, (196, 34)], EDGE, 2, 'stroke-dasharray="4 7"')
            + line([a, b], TEAL, 3) + line([(196 + 52 * math.sin(t * .11), 138 - 52 * math.cos(t * .11)) for t in range(11)], TEAL, 3)
            + glow_star(*a, 24, '#ffd48a') + glow_star(*b, 15, '#9dbdff'))


def comet():
    """A comet with its tail, and the circles its light is measured in."""
    tail = ''.join(f'<path d="M168 150 L{x} {y} L{x + 26} {y + 34} z" fill="#7fe0c8" opacity="{o}"/>'
                   for x, y, o in ((410, 22, .16), (396, 40, .2), (356, 58, .24)))
    rings = ''.join(dot(168, 150, r, 'none', f'stroke="{AMBER}" stroke-width="2.5" stroke-dasharray="5 6"') for r in (36, 58))
    return stars(0, 0, W, H, 50, 57, (.6, 1.7)) + tail + glow_star(168, 150, 20, '#8ff0d6') + rings


ART: Dict[str, Callable[[], str]] = {
    'origin': telescope_origin, 'seestar': telescope_seestar, 'dwarf': telescope_dwarf, 'dslr': dslr, 'astro-camera': astro_camera,
    'folder': folder_art, 'start': start, 'picture': finished, 'star-colour': star_colour, 'gradient': gradient, 'clean-sky': clean_sky,
    'denoise': denoise, 'tighten': tighten, 'stretch': stretch, 'curve': curve, 'install': install, 'browser': browser, 'app': app,
    'siril': siril, 'sample': sample, 'samples': samples, 'gallery': gallery, 'finish': finish, 'check': check, 'fix': fix,
    'gas': gas, 'gas-plain': gas_plain, 'gas-filtered': gas_filtered, 'gas-both': gas_both, 'trail': trail, 'file-check': file_check,
    'send': send, 'grating': grating, 'streak': streak, 'chart': chart, 'spectrum': spectrum, 'exposures': exposures, 'eclipse': eclipse,
    'pipeline': pipeline, 'seeing': seeing, 'advanced': gears_of_nights, 'whitepaper': paper_one, 'papers': papers, 'compare': compare,
    'terminal': terminal, 'new': new, 'versus': versus, 'share': share, 'every-frame': every_frame, 'install-windows': install_windows,
    'install-mac': install_mac, 'install-linux': install_linux, 'reads': reads, 'no-cloud': no_cloud, 'cards': cards,
    'light-curve': light_curve, 'double-star': double_star, 'comet': comet,
}


def svg(name: str) -> str:
    body = ART[name]()
    used = [g for g in DEFS.split('\n') if 'id="' not in g or f'url(#{g.split(chr(34))[1]})' in body or 'id="n"' in g]
    sky = stars(0, 0, W, H, 16, hash_name(name), (.5, 1.1)) if name in ('origin', 'seestar', 'dwarf', 'dslr', 'astro-camera', 'every-frame') else ''
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">' + ''.join(used)
            + f'<rect width="{W}" height="{H}" fill="url(#n)"/>{sky}{body}</svg>\n')


def main(argv: List[str]) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in argv or ART:
        (OUT / f'{name}.svg').write_text(svg(name), encoding='utf-8', newline='\n')
    print(f'{len(argv or ART)} pictures in {OUT}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
