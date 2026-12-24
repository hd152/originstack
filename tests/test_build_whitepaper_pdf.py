"""tools/build_whitepaper_pdf.py: the print page (no browser, no network)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location('build_whitepaper_pdf', ROOT / 'tools' / 'build_whitepaper_pdf.py')
bw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bw)

PAGE = """<html><body><h1>A Paper</h1>
<p class="byline">Ann Author &middot; 14 December 2026</p>
<p class="lede">Technical paper describing OriginStack 9.8.7, the archived release cited below.</p>
<p class="lede">Cite as: Author, A. (2026). Zenodo. <a href="https://doi.org/10.5281/zenodo.123">x</a> (PDF).</p>
<article class="paper"><h2 id="s1">1. Intro</h2><p>See <a href="#s1">Section 1</a>, <a href="how-it-works.html">how</a>
and <a href="https://example.org/">out</a>.</p><pre><code class="language-latex">x = \\frac{a}{b}</code></pre></article>
</body></html>"""


def test_page_facts():
    f = bw.page_facts(PAGE)
    assert f == {'title': 'A Paper', 'author': 'Ann Author', 'date': '14 December 2026',
                 'version': '9.8.7', 'doi': '10.5281/zenodo.123', 'correction': ''}


def test_print_html():
    out = bw.print_html(PAGE)
    assert 'Ann Author · 14 December 2026 · describes OriginStack 9.8.7' in out
    assert 'https://doi.org/10.5281/zenodo.123' in out
    assert 'href="https://originstack.site/how-it-works.html"' in out
    assert 'href="https://example.org/"' in out
    assert 'href="#s1"' not in out and 'See Section 1' in out          # in-page link: plain text
    assert 'language-latex' in out and 'katex.render' in out
    assert 'class="byline"' not in out                                 # article only
    assert 'zenodo.999' in bw.print_html(PAGE, doi='10.5281/zenodo.999')
    assert 'DOI <a' not in bw.print_html(PAGE, doi='')


def test_the_real_page_has_what_the_header_needs():
    f = bw.page_facts((ROOT / 'docs' / 'whitepaper.html').read_text(encoding='utf-8'))
    assert f['author'] and f['date'] and f['doi'].startswith('10.5281/zenodo.')
    assert (ROOT / 'VERSION').exists() and f['version'].count('.') == 2


def test_missing_parts_are_named():
    with pytest.raises(ValueError, match='byline'):
        bw.page_facts('<h1>x</h1>')


def test_correction_notice_is_printed_in_the_header():
    page = PAGE.replace('<p class="lede">Cite as:',
                        '<p class="lede correction">Correction, 1 January 2027: a figure was wrong.</p>\n<p class="lede">Cite as:')
    assert bw.page_facts(page)['correction'] == 'Correction, 1 January 2027: a figure was wrong.'
    out = bw.print_html(page)
    assert '<p class="correction">Correction, 1 January 2027: a figure was wrong.</p>' in out
    assert '<p class="correction">' not in bw.print_html(PAGE)
