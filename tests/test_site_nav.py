"""The website's navigation bar and search index (tools/site_nav.py)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'
sys.path.insert(0, str(ROOT / 'tools'))

import build_site_i18n  # noqa: E402
import site_nav  # noqa: E402

PAGES = sorted(p.name for p in DOCS.glob('*.html'))


def test_every_page_is_in_the_menu_and_every_menu_link_exists():
    linked = {href.split('#')[0] for href in site_nav.links() if '://' not in href}
    missing = [p for p in PAGES if p not in linked and p not in ('index.html', '404.html')]
    assert not missing, f'add to site_nav.MENUS: {missing}'
    for href in linked - {'./'}:
        assert (DOCS / href).exists(), href
    assert 'id="get"' in (DOCS / 'index.html').read_text(encoding='utf-8')


def test_every_page_is_built_by_the_site_script():
    assert set(PAGES) == set(build_site_i18n.PAGES + build_site_i18n.ENGLISH_ONLY + ['404.html'])


@pytest.mark.parametrize('page', PAGES)
def test_the_bar_is_on_the_page_once_and_marks_it(page):
    text = (DOCS / page).read_text(encoding='utf-8')
    assert text.count('<div class="site-bar">') == 1
    assert text.count('aria-current="page"') == (page in site_nav.links())
    assert text.count('id="main-content"') == 1, 'the skip link needs its target'


@pytest.mark.parametrize('page', PAGES)
def test_links_within_the_page_have_their_target(page):
    text = (DOCS / page).read_text(encoding='utf-8')
    targets = set(re.findall(r'\b(?:id|name)="([^"]+)"', text))
    missing = sorted({h for h in re.findall(r'href="#([^"]+)"', text)} - targets)
    assert not missing, missing


def test_404_links_work_from_any_depth():
    block = site_nav.nav_block('404.html')
    for url in re.findall(r'\b(?:href|src)="([^"]+)"', block):
        assert url.startswith(('/', 'https://', '#')), url


def test_translated_bar_uses_the_catalog_and_marks_english_pages():
    block = site_nav.nav_block('index.html', lambda s: {'Guides': 'Anleitungen'}.get(s, s),
                               translated=['privacy.html'])
    assert '<summary>Anleitungen</summary>' in block
    assert '<a href="docs.html" hreflang="en">' in block and '<a href="privacy.html">' in block


def test_search_index_points_at_real_anchors_and_finds_sections_and_options():
    data = json.loads((DOCS / 'search-index.json').read_text(encoding='utf-8'))
    pages = [name for name, _title in data['pages']]
    assert set(pages) == set(PAGES) - {'404.html'}
    assert all(title for _name, title in data['pages'])
    texts = {name: (DOCS / name).read_text(encoding='utf-8') for name in pages}
    for number, anchor, _heading, _text in data['parts']:
        assert not anchor or f'id="{anchor}"' in texts[pages[number]], (pages[number], anchor)
    options = [row[2] for row in data['parts'] if pages[row[0]] == 'command-line.html']
    assert any(o.startswith('--drizzle-scale') for o in options)
    # neither the bar itself nor scripts are searched
    assert not any('Install it or try it' in row[3] or 'addEventListener' in row[3] for row in data['parts'])


def test_search_index_part():
    page = ('<body><header><h1>Title</h1><p class="toc"><a href="#a">Skip me</a></p></header>'
            '<section id="a"><h2>First <em>part</em></h2><p>One.</p><dl><dt>Name<code>--x</code></dt>'
            '<dd>Two &amp; three</dd></dl></section><footer>no</footer></body>')
    data = json.loads(site_nav.search_index({'p.html': page}))
    assert data == {'pages': [['p.html', 'Title']],
                    'parts': [[0, 'a', 'First part', 'One. Name --x Two & three']]}
