"""Build the whitepaper PDF from docs/whitepaper.html (the copy archived on Zenodo).

    python tools/build_whitepaper_pdf.py -o whitepaper.pdf [--doi 10.5281/zenodo.N] [--html-only]

The print page holds the article only, with a header taken from the web page itself: the
author and date from its byline, the release from its lede ("Technical paper describing
OriginStack X.Y.Z"), a correction notice from a ``<p class="lede correction">`` if it has one,
and the DOI from its Cite-as line (``--doi`` overrides it: a new Zenodo
version's DOI is reserved on its draft, so put it in the Cite-as line and rebuild). Links
become absolute, in-page links plain text, and the LaTeX blocks are typeset by KaTeX
(fetched from jsdelivr: this step needs the network). Headless Chrome or Edge prints it
on A4. With PyMuPDF installed the PDF is checked for untypeset LaTeX afterwards.

New Zenodo version: dev-notes/maintenance.md (tools/upload_zenodo.py --new-version).
"""
from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
SITE = 'https://originstack.site/'
KATEX = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/'
BROWSERS = [
    r'C:\Program Files\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
    r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
    r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
]
BROWSER_NAMES = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'chrome', 'msedge']

CSS = """
@font-face {{ font-family: 'SS4'; src: url('{fonts}source-serif-4-normal-latin.woff2') format('woff2'); font-weight: 200 900; }}
@font-face {{ font-family: 'BG'; src: url('{fonts}bricolage-grotesque-normal-latin.woff2') format('woff2'); font-weight: 200 800; }}
@page {{ size: A4; margin: 20mm 19mm 20mm 19mm;
  @bottom-center {{ content: counter(page); font: 9pt 'SS4', serif; color: #555; }} }}
html {{ font: 10.5pt/1.45 'SS4', Georgia, serif; color: #111; }}
body {{ margin: 0; }}
h1 {{ font-family: 'BG', sans-serif; font-size: 19pt; line-height: 1.2; margin: 0 0 8pt; }}
.meta {{ text-align: left; font-size: 10pt; color: #333; margin: 0 0 3pt; }}
.correction {{ font-size: 9.5pt; margin: 8pt 0 0; padding: 5pt 7pt; border: .6pt solid #333; text-align: left; }}
.note {{ font-size: 9pt; color: #444; margin: 6pt 0 16pt; padding-bottom: 10pt; border-bottom: .6pt solid #999; }}
h2 {{ font-family: 'BG', sans-serif; font-size: 13pt; margin: 16pt 0 5pt; break-after: avoid; }}
h3 {{ font-family: 'BG', sans-serif; font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }}
p {{ margin: 0 0 6pt; text-align: justify; hyphens: auto; }}
ul, ol {{ padding-left: 16pt; margin: 0 0 6pt; }} li p {{ margin: 0 0 3pt; }} ol li p {{ text-align: left; }}
a {{ color: #123f7a; text-decoration: none; word-break: break-word; }}
code {{ font-family: Consolas, monospace; font-size: 9pt; }}
pre {{ margin: 6pt 0 8pt; white-space: pre-wrap; }}
.eq {{ margin: 8pt 0 10pt; text-align: center; break-inside: avoid; }}
.paper-table {{ margin: 4pt 0 10pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.3pt; line-height: 1.3; }}
th, td {{ border-bottom: .4pt solid #bbb; padding: 3pt 5pt 3pt 0; vertical-align: top; text-align: left; }}
th {{ border-bottom: .8pt solid #333; font-family: 'BG', sans-serif; }}
tr {{ break-inside: avoid; }} thead {{ display: table-header-group; }}
img {{ max-width: 100%; }}
"""

TYPESET = """<script>
document.querySelectorAll('pre > code.language-latex').forEach(function (c) {
  var d = document.createElement('div'); d.className = 'eq';
  katex.render(c.textContent, d, {displayMode: true, throwOnError: true});
  c.parentNode.replaceWith(d);
});
</script>"""


def _one(pattern: str, text: str, what: str) -> str:
    m = re.search(pattern, text, re.S)
    if not m:
        raise ValueError(f'docs/whitepaper.html: {what} not found')
    return m.group(1).strip()


def page_facts(src: str) -> dict:
    """Title, byline (author, date), release and Cite-as DOI of the web page."""
    byline = html.unescape(_one(r'<p class="byline">(.*?)</p>', src, 'the byline'))
    author, _, date = (part.strip() for part in byline.partition('\u00b7'))
    doi = re.search(r'Cite as:.*?https://doi\.org/(10\.\d+/[^"<\s]+)', src, re.S)
    correction = re.search(r'<p class="lede correction">(.*?)</p>', src, re.S)
    return {
        'title': _one(r'<h1>(.*?)</h1>', src, 'the <h1> title'),
        'author': author,
        'date': date,
        'version': _one(r'Technical paper describing OriginStack (\d+\.\d+\.\d+)', src, 'the release'),
        'doi': doi.group(1) if doi else '',
        'correction': correction.group(1).strip() if correction else '',
    }


def _absolute(m: re.Match) -> str:
    q, href = m.group(1), m.group(2)
    if href.startswith(('http', '#', 'mailto:')):
        return m.group(0)
    return f'href={q}{SITE}{href[2:] if href.startswith("./") else href}{q}'


def print_html(src: str, doi: Optional[str] = None, fonts: Optional[Path] = None) -> str:
    """The print page for the web page's source ``src``."""
    facts = page_facts(src)
    doi = facts['doi'] if doi is None else doi
    art = _one(r'<article class="paper">(.*?)</article>', src, 'the article')
    art = re.sub(r'href=(["\'])(.*?)\1', _absolute, art)
    art = re.sub(r'(?s)<a href="#[^"]*">(.*?)</a>', r'\1', art)        # in-page links: plain text
    fonts_url = (fonts or ROOT / 'docs' / 'fonts').resolve().as_uri() + '/'
    doi_line = f'DOI <a href="https://doi.org/{doi}">{doi}</a> · ' if doi else ''
    correction = f'<p class="correction">{facts["correction"]}</p>\n' if facts['correction'] else ''
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.unescape(facts['title'])}</title>
<link rel="stylesheet" href="{KATEX}katex.min.css">
<script src="{KATEX}katex.min.js"></script>
<style>{CSS.format(fonts=fonts_url)}</style></head><body>
<h1>{facts['title']}</h1>
<p class="meta">{facts['author']} · {facts['date']} · describes OriginStack {facts['version']}</p>
<p class="meta">{doi_line}Web version: <a href="{SITE}whitepaper.html">originstack.site/whitepaper.html</a> · Code: <a href="https://github.com/hd152/originstack">github.com/hd152/originstack</a></p>
{correction}<p class="note">OriginStack is free software under the GNU GPL v3.</p>
{art}
{TYPESET}
</body></html>"""


def find_browser() -> Optional[str]:
    for p in BROWSERS:
        if os.path.exists(p):
            return p
    for name in BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def print_pdf(browser: str, page: Path, out: Path) -> None:
    cmd = [browser, '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
           '--virtual-time-budget=15000', '--run-all-compositor-stages-before-draw',
           f'--print-to-pdf={out}', page.resolve().as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    if not out.exists() or out.stat().st_size == 0:
        raise RuntimeError(f'{browser} wrote no PDF')


def check_pdf(out: Path) -> Optional[str]:
    """A problem with the printed PDF, or None (also when PyMuPDF is not installed)."""
    try:
        import pymupdf
    except ImportError:
        return None
    with pymupdf.open(out) as doc:
        text = ''.join(p.get_text() for p in doc)
        pages = doc.page_count
    if '\\frac' in text or 'ParseError' in text:
        return 'untypeset LaTeX in the PDF (KaTeX not loaded: is the network up?)'
    print(f'  {pages} pages')
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('-o', '--out', default='originstack-whitepaper.pdf', help='PDF to write')
    ap.add_argument('--html', default=str(ROOT / 'docs' / 'whitepaper.html'), help='web page to print')
    ap.add_argument('--doi', help="DOI for the header (default: the page's Cite-as DOI)")
    ap.add_argument('--html-only', action='store_true', help='write the print HTML beside --out and stop')
    a = ap.parse_args(argv)
    src = Path(a.html).read_text(encoding='utf-8')
    page_text = print_html(src, a.doi)
    out = Path(a.out).resolve()
    if a.html_only:
        page = out.with_suffix('.html')
        page.write_text(page_text, encoding='utf-8')
        print(f'written {page}')
        return 0
    browser = find_browser()
    if not browser:
        sys.exit('no Chrome or Edge found: use --html-only and print the page by hand')
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / 'whitepaper_print.html'
        page.write_text(page_text, encoding='utf-8')
        print_pdf(browser, page, out)
    problem = check_pdf(out)
    if problem:
        sys.exit(problem)
    print(f'written {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
