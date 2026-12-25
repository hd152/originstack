"""The website's navigation bar and search index, one definition for every page.

``MENUS`` is the site map: a page added to ``docs/`` goes in there (a test checks that every
page is reachable from the bar). ``tools/build_site_i18n.py`` writes the bar between the
``<!-- i18n:nav -->`` markers of every page, translated pages included, and
``docs/search-index.json``, the text the search box (``docs/site-nav.js``) looks through.
"""
from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

DOCS = Path(__file__).resolve().parent.parent / 'docs'
REPO = 'https://github.com/hd152/originstack'

# (menu, [(column heading, [(label, link)])]). Labels are looked up in i18n/site/<code>.json.
MENUS: List[Tuple[str, List[Tuple[str, List[Tuple[str, str]]]]]] = [
    ('Get started', [
        ('Your telescope or camera', [
            ('Celestron Origin', 'stack-celestron-origin.html'),
            ('ZWO Seestar', 'stack-seestar.html'),
            ('DWARF', 'stack-dwarf.html'),
            ('DSLR, mirrorless and astronomy cameras', 'other-cameras.html'),
        ]),
        ('Install it or try it', [
            ('Download and install', './#get'),
            ('Stack in your browser', 'stack-in-browser.html'),
            ('Use it in Siril', 'siril.html'),
            ('Try a sample session', 'try-sample-data.html'),
            ('All sample sessions', 'sample-sessions.html'),
        ]),
    ]),
    ('Guides', [
        ('Make a picture', [
            ('The desktop app', 'desktop-app.html'),
            ('Finish a picture', 'finish-a-picture.html'),
            ('Check a picture online', 'check-picture.html'),
            ('Understand the check-up', 'picture-check-up.html'),
            ('Combine with a dual-band filter', 'gas-layers.html'),
            ('Solar eclipse photos', 'solar-eclipse.html'),
        ]),
        ('Measure the sky', [
            ('What you can measure', 'science.html'),
            ('Report asteroids', 'report-asteroids.html'),
            ('Star spectra', 'star-spectrum.html'),
        ]),
    ]),
    ('How it works', [
        ('Step by step', [
            ('Overview', 'how-it-works.html'),
            ('Checking each frame', 'how-it-works-frames.html'),
            ('Aligning', 'how-it-works-registration.html'),
            ('Stacking', 'how-it-works-stacking.html'),
            ('Finishing', 'how-it-works-finishing.html'),
            ('Finishing steps, before and after', 'how-it-works-phase4.html'),
            ('Stretch gallery', 'how-it-works-stretches.html'),
        ]),
        ('Background', [
            ('Noise, sharpness and other basics', 'how-it-works-background.html'),
            ('Whitepaper', 'whitepaper.html'),
            ('Research papers', 'papers.html'),
        ]),
    ]),
    ('Results', [
        ('', [
            ('Gallery', 'gallery.html'),
            ("Next to the Origin's own stack", 'origin-vs-originstack.html'),
            ('Compared with other programs', 'compare.html'),
        ]),
    ]),
    ('Reference', [
        ('Look it up', [
            ('All documentation', 'docs.html'),
            ('Command-line options', 'command-line.html'),
            ('Advanced features', 'advanced.html'),
        ]),
        ('The project', [
            ("What's new", 'whats-new.html'),
            ('Project status', 'project-status.html'),
            ('Privacy', 'privacy.html'),
            ('Report a problem', REPO + '/issues'),
            ('Source code', REPO),
        ]),
    ]),
]
SKIP, MAIN, MENU, SEARCH = 'Skip to content', 'Main menu', 'Menu', 'Search'
ON_PAGE, DOWNLOAD, CLOSE = 'On this page', 'Download', 'Close'
SEARCH_LABEL = 'Search the whole site'
SEARCH_HINT = 'Try “drizzle”, “Seestar” or “RAW”'
SEARCH_NONE = 'Nothing found. Try another word.'
SEARCH_FAILED = 'The search could not be loaded.'
SEARCH_ENGLISH = 'This searches the English pages, so use English words.'

_NAV = re.compile(r'<!-- i18n:nav -->.*?<!-- /i18n:nav -->\n', re.S)


def links() -> List[str]:
    return [href for _m, cols in MENUS for _h, items in cols for _label, href in items]


def strings() -> List[str]:
    """Every English text of the bar, for the translation catalogs."""
    out = [SKIP, MAIN, MENU, SEARCH, ON_PAGE, DOWNLOAD, CLOSE, SEARCH_LABEL, SEARCH_HINT,
           SEARCH_NONE, SEARCH_FAILED, SEARCH_ENGLISH]
    for menu, cols in MENUS:
        out.append(menu)
        for heading, items in cols:
            out += [heading] * bool(heading) + [label for label, _href in items]
    return list(dict.fromkeys(out))


def nav_block(page: str, tr: Callable[[str], str] = lambda s: s,
              translated: Optional[List[str]] = None) -> str:
    """The bar for ``page``. ``translated``: on a translated page, the pages that exist in its
    language; links to the others are marked as English. Links are written for docs/
    (``build_site_i18n.localize`` moves them), except on the 404 page, which is served at
    any depth and needs them from the root."""
    root = page == '404.html'

    def url(href: str) -> str:
        if not root or '://' in href:
            return href
        return '/' + (href[2:] if href.startswith('./') else href)

    def t(s: str) -> str:
        return html.escape(tr(s), quote=True)

    out = ['<!-- i18n:nav -->',
           f'<a class="skip-link" href="#main-content">{t(SKIP)}</a>',
           '<div class="site-bar">',
           '  <div class="wrap">',
           f'    <a class="site-logo" href="{url("./")}"><img src="{url("img/logo-dark-200.webp")}" '
           f'srcset="{url("img/logo-dark-200.webp")} 200w, {url("img/logo-dark-400.webp")} 400w" '
           'sizes="130px" alt="OriginStack" width="920" height="256"></a>',
           f'    <nav class="site-menu" id="site-menu" aria-label="{t(MAIN)}">']
    for menu, cols in MENUS:
        here = any(href == page for _h, items in cols for _l, href in items)
        mark = ' class="here"' if here else ''
        out.append(f'      <details name="site-menu"{mark}><summary>{t(menu)}</summary>')
        out.append('        <div class="menu-panel">')
        for heading, items in cols:
            out.append('          <div>')
            if heading:
                out.append(f'            <p>{t(heading)}</p>')
            out.append('            <ul>')
            for label, href in items:
                extra = ' aria-current="page"' if href == page else ''
                if translated is not None and href.endswith('.html') and href not in translated:
                    extra += ' hreflang="en"'
                out.append(f'              <li><a href="{url(href)}"{extra}>{t(label)}</a></li>')
            out += ['            </ul>', '          </div>']
        out += ['        </div>', '      </details>']
    out += [f'      <details name="site-menu" class="on-page" hidden><summary>{t(ON_PAGE)}</summary>'
            '<div class="menu-panel"><ul></ul></div></details>',
            '    </nav>',
            '    <div class="site-tools">',
            f'      <a class="site-search-open" href="{url("docs.html")}">'
            '<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/>'
            f'<path d="M12.7 12.7 18 18"/></svg><span>{t(SEARCH)}</span></a>',
            f'      <a class="site-download" href="{url("./#get")}">{t(DOWNLOAD)}</a>',
            f'      <a class="site-menu-open" href="{url("docs.html")}">{t(MENU)}</a>',
            '    </div>',
            '  </div>',
            '</div>',
            f'<dialog class="search-box" id="search-box" aria-label="{t(SEARCH_LABEL)}">',
            '  <div class="search-head">',
            f'    <input type="search" aria-label="{t(SEARCH_LABEL)}" placeholder="{t(SEARCH_HINT)}" '
            'autocomplete="off" spellcheck="false" data-site-search="search-results">',
            f'    <button type="button">{t(CLOSE)}</button>',
            '  </div>']
    if translated is not None:
        out.append(f'  <p class="search-note">{t(SEARCH_ENGLISH)}</p>')
    out += [f'  <div id="search-results" class="search-results" aria-live="polite" data-none="{t(SEARCH_NONE)}" '
            f'data-failed="{t(SEARCH_FAILED)}"></div>',
            '</dialog>',
            f'<script src="{url("site-nav.js")}" defer></script>',
            '<!-- /i18n:nav -->']
    return '\n'.join(out) + '\n'


def with_nav(text: str, page: str, tr: Callable[[str], str] = lambda s: s,
             translated: Optional[List[str]] = None) -> str:
    """``text`` with the bar inserted after <body>, or refreshed, and an id on <main>."""
    block = nav_block(page, tr, translated)
    if _NAV.search(text):
        text = _NAV.sub(lambda m: block, text, count=1)
    else:
        text = re.sub(r'(<body[^>]*>\n)', lambda m: m.group(1) + block, text, count=1)
    if 'id="main-content"' not in text:
        text = text.replace('<main>', '<main id="main-content">', 1)
    return text


# ── search index ─────────────────────────────────────────────────────────

_ANCHORS = {'section', 'div', 'article', 'details', 'h2', 'h3', 'figure', 'dl'}
_BLOCKS = {'p', 'li', 'dt', 'dd', 'td', 'th', 'tr', 'div', 'section', 'figcaption', 'summary', 'br',
           'caption', 'pre', 'h1', 'h2', 'h3', 'h4', 'ul', 'ol', 'figure'}
_IGNORE = {'script', 'style', 'svg', 'footer', 'select', 'button', 'label', 'nav', 'title'}


class _Sections(HTMLParser):
    """A page as (anchor, heading, text) pieces: one per h2, h3 and command-line option."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ''
        self.parts: List[List[str]] = [['', '', '']]
        self.anchor = ''
        self.skip = 0
        self.heading: Optional[str] = None
        self.in_term = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if self.skip or tag in _IGNORE or 'toc' in (a.get('class') or '').split():
            self.skip += tag in _IGNORE or tag == 'p'      # nothing else is counted at its end tag
            return
        if tag in _ANCHORS and a.get('id'):
            self.anchor = a['id']
        option = tag == 'dt' and re.match(r'(opt|combine|spectrum|checkup|eclipse|archive)-', self.anchor)
        if tag in ('h1', 'h2', 'h3') or option:
            self.heading = tag
            if tag != 'h1':
                self.parts.append([self.anchor, '', ''])
        elif tag in _BLOCKS or (tag == 'code' and self.in_term):    # shown on its own line in a <dt>
            self.handle_data(' ')
        self.in_term = tag == 'dt' or (self.in_term and tag != 'dd')

    def handle_endtag(self, tag):
        if self.skip:
            self.skip -= tag in _IGNORE or tag == 'p'
            return
        if tag == self.heading:
            self.heading = None
        elif tag in _BLOCKS:
            self.handle_data(' ')

    def handle_data(self, data):
        if self.skip:
            return
        if self.heading == 'h1':
            self.title += data
        else:
            self.parts[-1][1 if self.heading else 2] += data


def _clean(text: str) -> str:
    text = re.sub(r'\$\$.*?\$\$|\\\(.*?\\\)', ' ', text, flags=re.S)   # the whitepaper's formulas
    return ' '.join(text.split())


def search_index(pages: Dict[str, str]) -> str:
    """JSON: ``pages`` [[file, title]], ``parts`` [[page number, anchor, heading, text]], one
    piece per line so a changed paragraph is a one-line diff."""
    names, rows = [], []
    for name, text in pages.items():
        body = _NAV.sub('', text)
        body = body[body.index('<body'):]
        p = _Sections()
        p.feed(body)
        p.close()
        # The home page's h1 is its slogan.
        title = 'OriginStack' if name == 'index.html' else _clean(p.title)
        names.append([name, title])
        for anchor, heading, words in p.parts:
            heading, words = _clean(heading), _clean(words)
            if heading or words:
                rows.append([len(names) - 1, anchor, heading, words])

    def dump(items):
        return ',\n'.join(json.dumps(i, ensure_ascii=False, separators=(',', ':')) for i in items)
    return '{"pages":[\n' + dump(names) + '\n],"parts":[\n' + dump(rows) + '\n]}\n'
